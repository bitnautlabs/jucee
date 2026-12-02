# Tests

What each C program in this folder checks, and the ways the code under test can
be wrong that it catches. The numbers are the test's own: other documents cite
a check by them (`make test-core-mm` (13)). Run from `ds4/`; a kernel test
needs this machine's GPU free (`scripts/gpu-test-guard.sh`, which the Makefile
runs first). The Python and shell checks are in
[`../docs/TESTING.md`](../docs/TESTING.md).

### `deepseek41_graph_bytes.c` (built by `make tests/deepseek41_graph_bytes`, run by hand)

Prints the engine's own V4.1 stage graph bytes over a grid, and the dimensions
the formula reads, from the model file's header alone (`model_header.h`: the
file is never mapped and no tensor's data is read). A V4.1 pipeline stage is
sized with a port of `ds41_graph_slice_bytes`, and this program's output is
what that port is checked against. From `ds4/`:

```
head -c 67108864 MODEL > HEADER
tests/deepseek41_graph_bytes HEADER MODEL_BYTES > ../tests/ds41_graph_bytes.json
```

The console harness then requires the port to give every grid point to the
byte, the graph's buffers, the E4M3 weight copies counted beside a stage's
weights (the fifth figure) and the prefill workspace batched sessions share
(the sixth, `ds41_workspace_slice_bytes`: the chunk's row buffers, the carry
rows, the Engram rows read ahead and the matmul's half-activation buffer),
which the plan takes off each further session outside a pipeline. Rerun it
when any of them changes.

### `family_graph_bytes.c` (built by `make tests/family_graph_bytes`, run by hand)

Prints the engine's own one-session cache and buffers for a GLM-5.3, DeepSeek
V4 or Qwen3.8 stage over a grid, from the model file's header alone
(`model_header.h`: the file is never mapped and no tensor's data is read). The
planner prices a stage's cache and buffers with a port of each family's
arithmetic (`supervisor/planner.c`, `stage_caches` and `stage_buffers`), and
this program's output is what that port is checked against. From `ds4/`:

```
head -c 67108864 MODEL > HEADER
head -c 67108864 DFLASH_DRAFTER > DRAFTER_HEADER
tests/family_graph_bytes HEADER MODEL_BYTES [DRAFTER_HEADER DRAFTER_BYTES] > ../tests/<family>_graph_bytes.json
```

Each point is `[ctx, first layer, last layer, KV bytes, buffer bytes, shared
bytes, MTP bytes, DFlash bytes]`, as the engine plans one session on a stage
of those trunk layers: GLM's own slice (`glm_family_slice_context`'s
arithmetic), and every other family's whole model (`graph_context`), which is
what it admits a stage at. The shared bytes are the part of the buffers the
sessions share. The MTP bytes are GLM-5.3 Flash's MTP chain's own buffers and
its prime rows on the whole model (`glm_engine_mtp_session_bytes`,
`glm_engine_mtp_prime_rows_bytes`), 0 on a slice. The DFlash bytes are the
drafter's buffers on a stage that ends at the trunk's last layer
(`glm_dflash_stage_bytes`), from the GLM drafter whose header copy is the
third argument; its keys are printed as `drafter`. `shape` is the header's
keys as the supervisor's probe reads them (`supervisor/gguf.c`), so the port is
given what it is given in the app. The console harness then requires the port
to give every point to the byte. Rerun it when either changes, with no
`DS4_*` setting in the environment: the grid is the engine's defaults.
On Metal, Qwen3.8 adds two figures for the whole model: the maximum retained
frontier bytes per member (live row, rewind slots, and eligible prefill
snapshots), and the cold one-row priming scratch beyond that frontier.
`wideBatch` is the one-time cold 32-row arena; `wideBatchTables` breaks out
its GDN and attention tables. `qwenDraftHead` records `output.weight`'s
type, input columns, vocabulary rows, and selected base rows. `wideShortlist`
is the resident and peak upload size of that head's default Q4 shortlist
when the source tensor is Q8_0, otherwise both are zero. None of these
optional allocations reduce the ordered session count.

### `hy4_graph_bytes.c` (`make test-hy4-engram-decode`; `make test-hy4-graph-bytes`, a model test)

Built with `ds4_gpu_tensor_alloc`, `_free` and `_write` swapped for counting
stand-ins, so it sees every buffer the HY4-Flash graph asks for and what is
written into it, with no GPU.

`--engram-decode` takes no model. It gives `hy4_engram_stage` the four Engram
modules' buffers and a four-row table at offset 4096 of an unlinked file
holding the 254 finite E4M3 codes, with each module, read and column reading
its own row. Through the file descriptor and through the leader
(the HY4 family hook served by `ds4_disk_rows_serve` over a socket pair)
every value must be the E4M3 value bit for bit, computed as
`tests/test_engram.c` computes it. A row holding 0x7F, and then one holding
0xFF, must be refused with EDOM on both paths.

With `MODEL [ORIGINAL_FILE_BYTES]` (a header copy is enough) it adds up, for
each grid point, the bytes `hy4_graph_alloc` allocates, the layer caches among
them, and what a second session borrowing the first's scratch allocates.
With at least 96 rows, the prefill experts' process scratch uses the larger
of the grouped tiles' gate, up, down and ID map buffers and the tensor-unit
path's reused mid/down buffer, sorted half rows, half input, lists, counts,
offsets and list blocks. A tensor world also needs the latter path's owner
mask. The model's expert mapping and the device's tensor capability select
one of these paths; shorter remainders allocate neither. `DS4_HY4_MOE_NAX=0`
prices grouped tiles alone, and `DS4_HY4_MOE_TILES=0` prices neither.
On HY4's sparse SSD registration, neither resident expert path allocates
those tiles. Ordinary matmul and head matmul share one retained half
activation buffer: the larger staging span wins. Ordinary compatible
projections can allocate it below 96 rows; the head projections can grow
it from 96 rows with `DS4_HY4_ROWDOT_MM` on. Tensor workers that execute
only experts do not stage dense or head activations. Admission uses the
full-head high-water span for head-split ranks because the split may
change between prefill and decode, or the leader may run alone.
When a shorter chunk can use a padded 32-row matmul remainder, the retained
float input, float output and half input buffers add to that main staging
span. Each buffer uses its own high-water extent, including when the
largest admitted chunk is aligned. BF16 uses the core staging only when
its single-projection wide/multi path actually falls back. These
process-wide allocations are charged even without workspace lending.
The check compares the context's cache,
process scratch and lendable graph workspace with these terms and the
counted allocations, and checks that every allocated buffer is freed once.
The output `../tests/hy4_graph_bytes.json` has grid points `[ctx, first layer,
last layer, graph bytes, shared bytes, process bytes]`. The shared figure
includes process bytes. Its `tensor` points are `[ctx, chunk, world, KV
element bytes, head split, worker first, leader first, worker extra,
leader extra]`, counted against the actual graph with workspace lending.
These omit model weights, companions and reserve, and include one packed
link per rank process. The graph owns one compact exact routed-sum row per
prefill row: 13,824 bytes for 1,536 low 64-bit limbs and signed high bytes.
Refresh the fixture from the first 32 MiB of the Q4_K_M file's first part:

```
tests/hy4_graph_bytes HEADER 104986517504 > ../tests/hy4_graph_bytes.json
```

`make test-hy4-graph-bytes` adds `--check-header-contracts`: Engram tables
that are absent or have exact or padded capacity are accepted; a table one
row short is rejected. It also drives startup admission at 256K through
the engine: a resident HY4 helper or Pipeline stage is charged for the loaded
slice, and a dense-only streamed slice reserves no expert cache even when
a budget is requested. A routed slice reserves the larger of its aligned
cache plus concurrently live address and host tables, or one pageable
expert triplet with a compact term after that cache has been released.
The startup contract checks the half-activation high water below and at
the 96-row head matmul edge, independent of resident expert tiles. It also
checks forced padded tails at the 192/193-row boundary and below an
aligned 224-row cap, compares forced staged and disabled-tail paths, and
checks when wide, multi and split-K flags make BF16 core staging reachable.
With `DS4_HY4_MOE_PER_ROW=1`, a routed streamed slice instead reserves a
page-rounded pack of the row's selected experts and remapped IDs plus its
pread tasks; automatic, count and byte cache requests all use that pack.
The test also compares cold admission with the incremental cost of a
second session with and without lending, for tensor leaders and workers.

`tests/hy4_graph_bytes MODEL --vision MMPROJ` binds the HY4 vision header
without running the tower. It checks that the shipped 72-wide attention heads
and distributed folded projector bind, then rejects a head count of eight
(144-wide heads), wrong newline and bias vectors, a non-square position table,
a short patch matrix, and a quantized projector row not packed on blocks.

### `model_header.h` (included by `tests/deepseek41_graph_bytes`, `tests/family_graph_bytes`, `tests/muse_graph_bytes`)

Reads the model's metadata and tensor table into memory from the file's first
bytes: never a mapping of the file, and no tensor's data. What the graph-bytes
programs need is the shapes. On 2026-10-25, opening a 365 GB V4.1 file with
`model_open` for them paged ~152 GiB in, and the 128 GB MacBook Pro stopped
answering its watchdog. Include it after `ds4_unity.c`.

`file_size` is the original file's size when the path is a copy of its first
bytes (`head -c`), and 0 for the file itself. Nothing is run against a model
file larger than the machine's free memory outside the app, so the programs are
given a header copy and the size.

### `muse_arena.h` (included by `make test-muse-kernels`)

Synthetic weights for the Muse Spark tests: rows written in the file's own
block formats into an anonymous mapping that stands in for the model map, each
with a double shadow holding the values a decoder reads back, so the reference
computes with what the GPU computes with. The writers follow
`tests/test_qwen4_kernels.c`'s (random valid blocks, not a quantizer's search),
with Q6_K added for Muse's q, output and head.

### `muse_graph_bytes.c` (built by `make tests/muse_graph_bytes`, run by hand)

Prints the engine's own Muse Spark stage graph bytes over a grid, each point
`[ctx, first layer, last layer, graph bytes, shared bytes]` (the part of the
scratch its batched sessions share), and the dimensions the formula reads, from the model file's header alone: nothing is
mapped onto the GPU. A Muse Spark stage is sized with a port of
`muse_graph_slice_bytes`, and this program's output is what that port is
checked against. From `ds4/`:

```
tests/muse_graph_bytes MODEL > ../tests/muse_graph_bytes.json
```

`MODEL` may be a copy of the file's header alone, as the tokenizer test takes.
The console harness then requires the port to give every grid point to the
byte, and the page's sliding-layer rule to match the file's pattern. Rerun it
when the Muse graph's buffers change.

### `muse_ref.h` (included by `make test-muse-kernels`)

The Muse Spark layer in double precision, step by step. llama.cpp's
`muse-spark.cpp` and mlx-lm's `muse_spark.py` agree on every step; where they
round differently, this follows llama.cpp's f32. The kernel test and the graph
test compare the Metal graph against these functions, so a disagreement names
its step. Every dimension is a parameter, so the same code checks the model's
shapes and a test's small ones.

Matrices are rows of inputs, as the GGUF stores them: `W[o * in + i]` is the
weight from input `i` to output `o`, so `y[o] = sum_i x[i] * W[o][i]`.

### `qwen_attn_bench.c` (no make target; run as `qwen_attn_bench [L] [iters]`)

A standalone Qwen3.5 full-attention kernel bench. It times
`ds4_gpu_qwen35_attention` on story-scale chunk shapes without loading the
model. The kernel receives f32 queries in `[token, head, dim]` row-major layout
(`nb02 = dim*4` for head-major rows) and an f16 KV cache `[kv_head, cap, dim]`;
the bench feeds the same layout directly, so the numbers are kernel time only
(no per-chunk repack).

Memory budget at `L=31192`: q and out 2 x 77 MB f32, KV 2 x 32 MB f16, about
218 MB. Print and obey the budget before running. No shape above `L=65536`.
A correctness spot-check runs at `min(L, 2048)` against a CPU f32 reference.

### `qwen_forward.h` (included by `make test-qwen-numerical` and `make test-qwen-scorer-e2e`)

The shared native C forward pass for Qwen3.5-0.8B, used by the numerical gate
and the end-to-end scorer gate so both share one source of truth for the
24-layer forward: GDN layers, full-attention layers (with optional
per-position score capture), MLP, final RMSNorm and the tied LM head. The
equations mirror `docs/QWEN_NUMERICAL_GATE.md`. All arithmetic is float32.

- `gguf_load(path)` opens and validates the DS4-custom GGUF.
- `qwen_forward(g, ids, T, want_scores)` runs the forward and returns a
  `qwen_out`.

`qwen_out` holds:

- `gdn_state[layer]`: `NVH*KHD*VHD` floats (GDN layers only, else NULL);
- `layer_scores[li][kp]`: the softmax score at the last query position `T-1`
  over key `kp`, max over heads (full-attention layers only, else NULL),
  length `T` when present;
- `final_hidden`: `T*HIDDEN` floats (after the final RMSNorm).

The caller frees everything in `qwen_out`. The GGUF and weight buffers are
owned by the caller (load the weights once, reuse them across forwards).

### `qwen_scorer_select.h` (included by `make test-qwen-scorer-select` and `make test-qwen-scorer-e2e`)

The shared native C implementation of the DS4 scorer's selection and
compression, so the standalone selection gate and the end-to-end scorer gate
share one source of truth. It mirrors `probes/sp_scorer.py`'s selection block
(the pinned source of truth): the mean over lookahead steps is done by the
caller and passed in as `imp`; this code applies per-message avg-pool smoothing
(width `pool`), chunking, per-chunk scoring, structural-span forcing, top-`keep`
ranking, range merge, and delimiter join.

`scorer_select(imp, prompt, plen, offsets, msgs, n_msgs, n_struct,
struct_spans, pool, chunk, keep, delimiter, out)` fills a `qwen_sel_out`, which
holds arrays sized `MAXCHUNK` (chunk records), the merged output spans and the
compressed text. The caller frees the arrays with `scorer_select_free`.

### `test_core_bf16_store_fold.c` (`make test-core-bf16-store-fold`)

The BF16 store fold of DeepSeek V4.1's many-row passes: a producer stores its
output rounded to BF16 itself (`ds4_gpu_core_store_bf16_begin`/`_end` around it,
the family's `DS41_ROWS_ROUNDED`), so the separate rounding pass
(`kernel_core_bf16_linear`) does not run. No model; the weights are synthetic, at
V4.1's real widths. For every folded producer the reference is the producer and
then the pass, with `DS4_METAL_DISABLE_BF16_STORE_FOLD=1`, and every float of the
fold must equal it bit for bit; the first that does not prints a `FAIL` line with
both bit patterns and the run stops. The ways it can be wrong, each checked:

1. A rounding variant whose arithmetic is not the plain kernel's: the weighted
   RMS norm (5120, and 1280 and 512 in place), the HC weighted sum and its split
   form, the HC expand, the add of routed and shared (with the rounding's edges:
   ties both ways, the largest finite value, infinities, NaN, subnormals, signed
   zero), the shared SwiGLU, the core's tensor matmul in Q8_0 (q_a, kv, shared
   gate/up and down), the attention output (its low projection rounded inside
   it, then out_b), and the attention heads on the raw window, the mixed
   compressed rows and the indexed rows (the sixteen-head and the eight-head
   kernel). The expand's block is BF16, as every caller's is: its rounding
   variant rounds the block it reads as well (the one-row step's gate sum is
   expanded straight from the unrounded sum and relies on it), which is the
   identity on a BF16 block.
2. A producer that splits its rows (a body and a tail, a padded tail) rounding
   one part and not the other: every row count the paths use, 1, 2-8, 32, 2,048,
   7,788 and 8,192, so each dispatch shape and each tail is run.
3. A store past the output or a row left unwritten: outputs and 64 floats on
   each side of them are poisoned with a NaN first, and the guards must come
   back untouched.
4. A fold that never engages, which every comparison would pass because the
   untaken bracket falls back to the pass: where a producer's own store must
   round (the norms, HC, add and SwiGLU at every row count; the attention heads
   at every row count, the indexed ones from two rows; the Q8_0 matmul and the
   attention output from 32 rows on a GPU with tensor units) an untaken bracket
   fails the run. Elsewhere the line names the row counts that took the pass as
   `UNTAKEN`.

### `test_core_causal_comp_mask.c` (`make test-core-causal-comp-mask`)

Checks that the compressed-key mask of batched attention keeps causality
(`kernel_core_causal_comp_mask` in `core/core_attention.metal`, written by
`ds4_gpu_encode_causal_comp_mask` in `core/ds4_core_attention.m`). No model.
The ways it can be wrong, each checked:

1. The hazard is real in these kernels: with fewer than `top_k` causal
   compressed rows (the first `top_k * ratio` positions), the indexer's top-k
   returns -inf-scored future rows and the top-k mask enables them. Measured at
   DeepSeek V4's `top_k` (512) and ratio (4); the count is printed, and a count
   of zero fails, because then cases 2-4 would test nothing.
2. A future compressed row attended: batched decode
   (`ds4_gpu_attention_decode_mixed_batch_heads_tensor`) with a selection that
   includes future rows, at positions 0, 1, 2044 and 2048 (on both sides of the
   `top_k * ratio` edge), 1, 5 and 8 rows, compressed caches in f32 and f16, and
   four selections: no mask, every row, a pattern, none. Zero queries and sinks
   make attention uniform, so the output is the mean of exactly the visible
   values; a future row carries 8.0 and shows.
3. The same through the image path
   (`ds4_gpu_attention_visual_mixed_batch_heads_tensor`): raw keys inside the
   image stay bidirectional, compressed keys stay causal.
4. The same through the masked prefill entry, whose rows start at position 0.
5. A selected causal row dropped, or a stale buffer read: every output is
   poisoned with NaN first, and every selected causal row must be counted.

### `test_core_hc_pre_bf16.c` (`make test-core-hc-pre-bf16`)

GLM-5.3's seam in the core (`ds4_gpu_hc_expand_pre_bf16_tensor`,
`core/core_hc.metal`'s `kernel_core_hc_expand_pre_bf16`): the hand-off between
two sub-layers -- the expand of the one that ended, the norm and the BF16 mix of
the four streams, the split (pre, post and the Sinkhorn combination), the
collapse and its norm -- at GLM-5.3 Flash's shape (n_embd 4096, four streams, 24
mixes, sixteen groups a row). No model. The ways it can be wrong, each checked
bit for bit:

1. A row of several that is not the one-row call's: rows 2-8 at once against
   each row alone (each row its own count and partials).
2. A stale count: the last group resets the completion counter; the same call
   twice, and a call after one of more rows, must give the same bits.
3. The expand: with `block_out`, the streams written (x) must be the expand the
   plain path (`ds4_gpu_hc_expand_tensor`) writes, bit for bit.
4. A split read and written in place: GLM's session batch and decode pass the
   split as both the expand's input and the pre's output (`split_in` NULL);
   some rounds preload the split and pass it that way, rows at once against
   each row alone in place.
5. A write past an output: every output is poisoned first, and the rows past
   the call's must still hold the poison after it.

Then it times a call (one row, `has_expand`), its inputs fresh in turn, and its
plain path. The expand, then `ds4_gpu_hc_norm_mix_bf16_tensor` and the split's
own kernels, are GLM's fallback; only the expand is timed beside it here. And
at 1, 2, 3, 4 and 8 rows (a verify block's counts) it times the seam in one
dispatch against the expand then the pre (`ds4_gpu_hc_expand_split_tensor`,
then the seam kernel without its expand), the form a verify block ran and the
seam's fallback, prints how many words the two differ in, and fails if any
does.

### `test_core_indexer_topk.c` (`make test-core-indexer-topk`)

The indexer top-k's shared rank (`kernel_argsort_rank_shared_f32_i32_desc` after
`kernel_argsort_f32_i32_desc_shuffle_values`, `core/core_argsort.metal`) against
the rank kernel it stands in for (`DS4_METAL_DISABLE_TOPK_RANK_SHARED=1`) and
the merges (`DS4_METAL_DISABLE_TOPK_RANK=1`). No model. The ways it can be
wrong, each checked index for index in its place:

1. A score copied beside its index that is not the index's score, or the wrong
   run's: random scores at widths from 1,025 to 32,768, k of 1, 31 and 512.
2. Ties placed differently from the runs' network: i % 7, one constant, +-0
   with sparse positives, eighths, many exact zeros among signed products,
   subnormals, and values that straddle the k-th place and the run edges.
   From 16,384 entries both arms run the selection, which orders subnormals
   by their bits where the merges' comparisons flush them to zero (M5 Max,
   2026-10-31: top 1 of 16,384 subnormals, the selection 14,336 and the
   merges 0), so those rows are compared arm against arm only.
3. A short last run or a row read from another row: widths that leave a
   partial run (1,025, 1,875, 2,049, 4,097, 6,145, 10,000, 16,383) and 1, 2, 3,
   8, 16 and 17 rows (17 is past the shared rank's rows, so it runs the rank
   kernel on both arms), with the verify rows' -inf tails.
4. A write past the output: every output poisoned first, and the place after
   the last row must keep the poison on every arm.
5. The scores GLM-5.3 Flash makes: its decode scorer and its verify rows'
   scorer over an F16 key cache (32 heads of 128, pooled by four) at contexts of
   8,192, 32,768, 65,536 and 131,072, top 512, four inputs each; 1,024 is below
   GLM's dense limit (2,051), where decode attends every row and selects none.

6. A shuffle network that exchanges differently from the shared-memory one
   (`DS4_METAL_DISABLE_TOPK_SHUFFLE=1`): the same twelve patterns at the
   router's widths (1 to 1,024, one pass: 256 and 384 experts, k of 6, 8 and
   10) and the indexer's (to 32,768), 1 to 17 rows, and the 129,280-entry
   vocabulary argmax, index for index, every index inside its row.

Then it times the rank kernel and the shared rank at those contexts, the decode
row and three verify rows, and the two networks at router and indexer shapes.

### `test_core_topk_width.c` (`make test-core-topk-width`)

Whether the indexer top-k puts a row's picks in the same places when nothing
but its width changes, at HY4's shape (top 511 of pooled scores, pools of 4),
with scores full of exact ties (three values, all zero) and, as a control,
distinct ones. A verify must give each row one-row decode's picks in the same
order, because the attention sums the picked keys in that order.

1. Widths that differ by one masked column (`-FLT_MAX`) across each place the
   host changes its network or algorithm: 512/513, 1024/1025, 16383/16384, and
   600/601 and 2000/2001 beside them. A pair whose picks move fails.
2. The causal rows form (`ds4_gpu_indexer_topk_rows_tensor`) over seven rows
   against each row alone at its own position, at widths beside 512 and 1024.
   A row whose picks move fails.

Selected indices are poisoned first and a sentinel past the rows must survive.

### `test_core_indexer_score.c` (`make test-core-indexer-score`)

The indexer's verify-row scorer split by heads
(`kernel_core_indexer_scores_rows_heads`, `core/core_attention.metal`) against
the row kernel it stands in for (`DS4_METAL_DISABLE_INDEXER_ROWS_HEADS=1`). No
model. The ways it can be wrong, each checked score for score in its bits:

1. A head summed out of order, or a head's dot from another head's query:
   random keys and queries, keys split by sign, keys with exact zeros and
   large magnitudes beside -0 weights, and quarter-step values with ties.
2. A query row's visible rows misplaced: pos0 at the end of the context, so
   every query row but the last leaves a -inf tail; a row is -inf exactly when
   it is past that query row's visible rows.
3. A partial group of four keys: contexts whose pooled rows are 3 past a
   multiple of four (8,204, 32,780, 65,548, 131,084) beside 1,024, 8,192,
   32,768, 65,536 and 131,072.
4. A row count the verify path takes and the test does not: 1 to 7 rows, all
   of the row kernel's range.
5. A score left unwritten or a write past the scores: every score poisoned
   with a NaN first and 64 sentinels after the last; a poisoned score fails
   even when both arms leave it.
6. A key format: F16 (GLM-5.3's compact cache) and F32.

Then it times the two at 8,192, 32,768 and 65,536, one to four rows.

### `test_core_mm.c` (`make test-core-mm`)

The shared many-row matmul (`core/matmul.metal`, `core/ds4_core_matmul.m`):
every weight format the families' prefill projections take through the tensor
units, through the public entry points that reach it.

Two kernels compute it, MLX's tile layout (`kernel_core_mm_tile_*`) and the
direct-RHS matmul2d (`kernel_core_mm_*_n{32,64,128}`). The host picks one per
shape and device for speed only, so they must agree bit for bit. Both read the
activations as half, as the simdgroup `kernel_mul_mm` stages them.

The ways it can be wrong, each checked:

1. The two kernels part (a fragment's coordinates, the k order, a stride):
   every output of every case, `DS4_CORE_MM_KERNEL=tile` against `=rhs`, bit for
   bit, at every row count the tile kernel takes.
2. A row or column computed from the wrong weights or input (an index, a batch
   or a stride error, the half copy of the activations offset): every output
   against the simdgroup kernel (`ds4_gpu_set_quality` turns the tensor units off), which
   shares the half rounding of both operands but not the summation order: within
   2^-10 of the row's largest magnitude.
3. Rows or columns left unwritten: the output is poisoned with NaN first.
4. Writes past the output: a sentinel after it must survive.
5. The tensor path never running, so (2) compares the simdgroup kernel with
   itself: on every aligned case some bit must differ.
6. A token count the tensor kernels do not take whole (the aligned prefix
   through them and the simdgroup kernel for the rest, every format, 200 rows;
   9 rows all simdgroup) mixing the two paths wrong: the same check (2) covers
   those rows, and (5) counts 200 among the cases that must have run the tensor
   path.
7. The K-slice (a column window of the weight against a strided input): Q8_0
   kslice rows against an fp64 sum over the window.
8. A batch of matrices with output strides (DeepSeek V4's grouped attention
   output: group g's rank x group_dim matrix against its slice of each token's
   heads, into `[token][group][rank]`): the low tensor against fp64, at token
   counts the tensor path takes.
9. The same-input bracket (`ds4_gpu_core_mm_same_input`) reusing a half copy it
   should not: one command batch runs, with brackets and again without, a
   matmul on rows at one offset, two on the same rows at another offset of the
   buffer (the first must convert anew, the second skips its conversion), a
   matmul writing new values over those rows with the bracket closed, and the
   rows read again under a new bracket (closing must have forgotten the copy);
   every output of the bracketed run equal to the unbracketed run's bit for
   bit, Q8_0, Q4_K and F16 among them.
10. A producer's half rows (`ds4_gpu_core_mm_rows_have_half`) read wrong or not
    at all: x's halves written from the host as `(half)x`, registered, and two
    matmuls on a prefix of the rows give the unbracketed outputs bit for bit;
    the same with every half nudged by one ulp must change them (the matmul
    reads the copy, not x), and a matmul on rows at another offset inside the
    bracket must not take the copy. At 450 rows both matmuls' rows (450 and
    418) are not whole 32-row groups, so the staged tile reads the copy for all
    of them in one dispatch, on every device.
11. F32 weights (`ds4_gpu_matmul_f32_rows_core_tensor`, Qwen3.8's router): the
    rows it encodes against fp64 over the half-rounded weights and activations
    (within 2^-10 of the row's largest magnitude), the count it returns the
    whole 32-row groups, the rows past them left as they were, and nothing
    written past the output.
13. The staged tile (`kernel_core_mm_staged`, the picked kernel wherever it
    fits -- on an M5 Max under 1,024 rows -- so (1) already holds it to the
    direct-RHS kernel bit for bit at every row count, and the tail cases (12)
    hold its whole-row dispatch to the padded tail's bits; every case but (a)
    and (b) runs with `DS4_CORE_MM_STAGED_SMALL=0` and `DS4_CORE_MM_SPLITK=0`,
    the routing the forced kernels keep, so a count under 192 off a 32-row
    group is the simdgroup kernel's on both sides of (1), and (a) and (b)
    hold the defaults):
    a. Its bounded stores and clamped reads at a row count off a 32-row group
       under 192 rows (both defaults, as the app runs them;
       `DS4_CORE_MM_STAGED_SMALL=0` gives those counts to the simdgroup kernel): every row the core kernels' bits on the same rows
       zero-padded to whole groups, within tolerance of the simdgroup kernel,
       nothing past the output. Some bit must differ from the run with
       both switches at 0 (the simdgroup kernel), or the staged tile never took
       the rows.
    b. The K split (the default; `DS4_CORE_MM_SPLITK=0` keeps K whole) on grids of few tiles, every format:
       a partition's weight, input or output offset wrong, or the partials
       summed wrong, fails the simdgroup tolerance; nothing past the output;
       and some bit must differ from the unsplit run, which only the staged
       tile can give, so this also shows the picked kernel is the staged tile.

### `test_core_moe_lists.c` (`make test-core-moe-lists`)

The routed experts' lists (`ds4_gpu_core_moe_build_lists_tensor`,
`core/core_moe.metal`'s `kernel_core_moe_list_*`): each expert's (token, slot)
pairs, in pair order, built by a counting sort across the GPU. No model. The
ways they can be wrong, each checked against the definition (the pairs of each
expert in increasing order, on the host):

1. A list out of pair order, or a pair lost or written twice: every list and
   every count against the host's, entry for entry.
2. An id that is not an expert of this call taken as one: a slot another rank
   owns (-1) or an id at or past `n_expert` adds nothing.
3. A block's edge: pair counts that are not a multiple of the block (and under
   one block), a block whose pairs are all one expert (a hot expert whose list
   spans many blocks).
4. A write outside a list: the lists are poisoned first, and every entry at or
   past an expert's count must still hold the poison.
5. A stale offset table: a large call and then a smaller one reuse the blocks'
   scratch; the small call's lists must be its own.
6. Against the single threadgroup's appends and insertion sort
   (`DS4_METAL_MOE_LISTS_SERIAL=1`): equal, and the time a call at Qwen3.8's
   prefill chunk takes in each.

Shapes: the row counts the families' prefills take (1, 7, 255, 256, 257, 2,048,
2,056, 4,096, 8,192, 9,000), six, eight and ten slots, 16 to 512 experts.

### `test_core_round.c` (`make test-core-round`)

GPU-side rounds' shared pieces (`core/core_round.metal`, `core/ds4_core_round.m`,
and the KV store's position base in `core/core_attention.metal`). No model. The
ways they can be wrong, each checked:

1. The kept count off at an edge: the first draft rejected, every draft kept, a
   mismatch in the middle, a round of one row, a round of sixteen. Every case
   against the host's rule (`core/ds4_core_spec.c`'s: the token in hand and each
   draft the target's argmax agrees with before the first it does not).
2. A drafted stop kept: a draft that is a stop token and equals the target's
   argmax must end the round before it.
3. The arena moved wrong: the next round's first position (`pos0 + kept`), its
   token (the argmax after the last kept row), the drafter's row (`kept - 1`),
   the round count.
4. The ring's slot or contents wrong, its wrap included: five rounds into three
   slots, each slot read back.
5. The KV store placing a row elsewhere with its position on the GPU: the
   caches stored with a base in a buffer equal, bit for bit, those stored with
   the same position from the host -- on a ring as well -- and a row past the
   cache's end (no ring) is dropped, not written past it. Caches are poisoned
   first.

### `test_f16_rows_exact.c` (`make test-core-f16-rows-exact`)

The exact-rows F16 projection (`ds4_gpu_matmul_f16_tensor_impl`'s exact path in
`core/ds4_core_matvec.m`, `core/core_matvec.metal`'s
`kernel_mul_mv_f16_f32_4_rows2`..`8`) against the one-row call
(`ds4_gpu_matmul_f16_tensor`, one row each, `kernel_mul_mv_f16_f32_4`). No
model. At every shape its callers run (V4.1's compressor 5120 -> 512, its
indexer's 512 -> 128, 1280 -> 4096 and 5120 -> 32, its hyper-connection mix
20480 -> 24, and 4096 -> 512 and 1024) and at 1, 2, 3, 7, 8, 9, 15, 16, 257,
1032 and 2048 rows, with full-mantissa weights and inputs:

1. A row's sums apart from the one-row call's: every output float compared with
   `memcmp`, through V4.1's entry (`ds4_gpu_dsv41_projection_rows`) and through
   the verify-window cap's route (`ds4_gpu_set_verify_rows_exact(16)`, 2-16 rows), for
   the rows kernel and for the old grid of one-row dispatches
   (`DS4_METAL_DISABLE_F16_ROWS_EXACT=1`).
2. A row group or the remainder written short or at another row's offset: the
   output is filled with a NaN poison first, so a row left unwritten fails the
   compare.
3. Writes past the last row: a poisoned guard after the rows must survive.

The first miss ends it with a `FAIL` line naming the shape, the row count, the
path (`-window` for the verify window), how many floats differ, where, and the
first differing float's bits beside the one-row call's. At 1,032 and 2,048 rows
it prints the old grid's time beside the rows kernel's (median of five
synchronous calls).
### `test_core_spec_held.c` (`make test-core-spec-held`)

A held round (`core/ds4_core_held.m`, `ds4_spec_held_*` in `core/ds4_core_spec.c`):
the next verify encoded while the drafter's command buffer runs, committed only
once its tokens are staged. No model; a toy family on synthetic Q8_0 weights
whose verify adds each token's row to the cache row before it, stores it in the
cache and takes an argmax over a Q8_0 matvec, and whose drafter writes its own
cache row and the same logits, argmax and row scratch the verify writes. The ways
it can be wrong, each checked:

1. A held round that differs from the serial loop: 96 cycles run once serially
   and once held, with forced rejections, a one-row step every ninth cycle (a
   held round of two rows that does not match), and the tokens, the positions,
   the rounds encoded and every word of both caches compared bit for bit.
2. A dropped round that leaves a trace: before a drop (a first token that does
   not match, or a commit made after the round was held) the verify's cache
   rows, row scratch, logits and argmax are poisoned; after the drop and a
   drained queue every poisoned byte must still be there and the host state
   must be the one before the take; then the bytes are restored.
3. An encode that touches the host kept: a host write, read or pointer and a
   commit, flush, wait or second held round are refused while a round is
   held, the round is not kept, nothing is committed; a held round that
   reached a host write inside the loop is dropped and the cycle runs serially.
   A commit point (a split that may commit) passes inside a held encode
   without committing and the round is still kept.
4. A family's host state outside its graph struct (V4.1's DSpark state) moved
   by the encode in place: the toy's verify marks a side record as it is
   encoded; held, that record is registered with `ds4_spec_held_also`, must be
   the one before the round after every drop and refusal, and must end every
   word equal to the serial loop's.
### `test_core_q8_rows.c` (`make test-core-q8-rows`)

The Q8_0 matvec's rows of two to eight (`ds4_gpu_matmul_q8_0_legacy_tensor`'s
rows branch and `ds4_gpu_matmul_q8_0_kslice_tok_tensor`: the multi-token kernel
`kernel_mul_mv_q8_0_f32_tok<R>`, or `core/core_matvec.metal`'s
`kernel_mul_mv_q8_0_f32_rows` where `ds4_gpu_q8_rows_wins` measured it faster,
which no K slice is yet)
against the one-row call each row must equal: `ds4_gpu_matmul_q8_0_tensor`
at one row (`kernel_mul_mv_q8_0_f32`), and for a K slice the one-row K slice
(`ds4_gpu_matmul_q8_0_kslice_tensor`). No model. At every Q8_0 shape the
installed files run at two to eight rows (GLM-5.3 Flash and its DFlash drafter,
V4 and its DSpark drafter, V4.1, Qwen3.8, Muse Spark, each head included),
GLM-5.3 Flash's tensor-split K slices, and two edges no caller has (K 256, which
takes one simdgroup, and 4,097 outputs, which leave a threadgroup's last outputs
past the matrix), at 1-8 rows, with full-mantissa inputs, random int8 weights
and random half scales:

1. A row's sums apart from the one-row call's: every output float compared
   bit for bit, plain and with the bf16 store bracket (`ds4_gpu_core_store_bf16_begin`),
   for each arm: the multi-token kernel (`DS4_METAL_DISABLE_Q8_ROWS_REGS=1`),
   the same at eight outputs a threadgroup (`DS4_VERIFY_ROWS_R8`), the one-row
   kernel as a grid (`ds4_gpu_matmul_q8_0_decode_rows_exact_tensor` with
   `DS4_METAL_DISABLE_Q8_ROWS_REGS=1` and `DS4_METAL_DISABLE_Q8_EXACT_ROWS_TABLE=1`,
   since that entry otherwise takes the rows or multi-token kernel where its
   tables name one; its bf16 by the rounding pass as its callers do), the rows
   kernel at every shape and row count (`DS4_GPU_TEST_Q8_ROWS_EVERY_SHAPE`),
   whatever the table says, and the entry itself (`entry`: the same exact entry
   with no switch set, so it takes whatever form `ds4_gpu_q8_exact_rows_picks`
   or the earlier choice gives that GPU, shape and row count; it never takes the
   bf16 store, so its bf16 is the rounding pass after it, as for the grid).
2. A row left unwritten or written at another row's offset: the outputs are
   filled with a NaN poison first.
3. Writes past the last row: a poisoned guard after the rows must survive.
4. A bf16 store bracket the multi-token or rows kernel did not take.

Every arm runs at every shape and row count before anything fails: a line per
row count names each arm equal or how many floats differ, where, and the first
differing float's bits beside the one-row call's; a line per shape names the
arms exact at every row count; one `FAIL` line at the end counts the shapes
with an arm that is not. At every row count from two to eight it prints the
one-row call's time and each arm's (a batch of twenty calls, the median of five
batches; the grid and entry arms only at whole-matrix shapes), the K slices' too;
`ds4_gpu_q8_rows_wins` and `ds4_gpu_q8_exact_rows_picks` are read from those
lines, each GPU's own (SHARED_GPU_LAYER.md, the verify window).

With `QWEN4_PAIR_ROWS_TIME=1` it runs only Qwen3.8's delta-net qkv (2560 ->
10240) and gate (2560 -> 6144) projections at 2-8 rows, the way
`qwen4_graph_linear` issues them under a verify window's cap (16), in six
forms on one activations buffer:

- engine: the unpaired call main makes at five to eight rows (and at two to
  four with `DS4_QWEN4_Q8_PAIR_ROWS=0`): `ds4_gpu_core_mm_same_input(1)` as
  `qwen4_mixed_bracket` opens it, the two `ds4_gpu_qwen4_matmul_q8_0_tensor`
  calls `qwen4_gemv_rows` reaches for Q8_0 under the cap, into two output
  buffers as `g->qkv` and `g->z` are, then `ds4_gpu_core_mm_same_input(0)`;
- sequential: the same two calls without the bracket, both outputs in one
  buffer, so the gate's dispatch waits for the qkv's under any encoder layout
  (Metal tracks a buffer's hazards as a whole);
- qkv alone and gate alone;
- pair kernel: `ds4_gpu_qwen4_q8_pair_tensor` (`kernel_core_q8_concat_tok<R>`),
  `-` where it refuses (an M3 Ultra past one row);
- fix: what the engine runs with `DS4_QWEN4_Q8_PAIR_ROWS8` on, the pair, or the
  engine form where the pair refuses.

Each pair is preceded by an add that writes the activations from a pristine
copy (`ds4_gpu_add_tensor` with zeros), the layer's producer as the
hyper-connection mix is in the engine, so under any encoder layout a pair
starts after the one before it has read its rows. At every row count it first
checks each form once: the activations and every output the form writes
poisoned, then every output word against the one-row call on the same weights
and rows, the guard after the rows untouched; a refused pair kernel must leave
both outputs poisoned. Any miss prints `FAIL` and exits 1 before the timing.
Then a line a row count:

    pair rows: rows T: engine A us, sequential B us, qkv alone C us, gate alone D us, pair kernel E us, fix F us

each figure a pair's share of a batch of 34 (the delta-net layers of a
verify), the weights taken from eight copies in turn so none repeats within
eight pairs, the median of seven batches after one not counted. The header
line before them says whether `DS4_METAL_ENCODER_TIMELINE` was set, and
stderr's `ds4: encoder timeline ->` line that the timeline ran. The engine's
encoder timeline opens an encoder for every dispatch, and two
dispatches that share no written buffer may then run at once, as the qkv and
gate dispatches did on the Studio's timeline of a 7-row verify; with
`DS4_METAL_ENCODER_TIMELINE=/dev/null` this run takes that encoding, and
engine against sequential is what running them at once costs. Without it
everything is one serial encoder, as the engine runs without the timeline, and
engine against sequential is the bracket's cost.

### `test_core_router_sigmoid_fused.c` (`make test-core-router-sigmoid-fused`)

GLM-5.3 Flash's router and shared expert in one dispatch
(`ds4_gpu_router_bf16w_shared_mid_sigmoid_select_tensor`, `core/core_moe.metal`'s
`kernel_core_router_bf16w_shared_mid_sigmoid_select`) against the three
dispatches GLM-5.3 runs: the router's 16-bit matvec
(`ds4_gpu_matmul_bf16w_tensor`, `kernel_mul_mv_bf16w_f32_4`), the sigmoid select
(`ds4_gpu_router_sigmoid_select_tensor`, `kernel_core_router_sigmoid_select`) and
the shared mid (`ds4_gpu_shared_mid_swiglu_q8_0_tensor`). Meant to be exact. No
model. The ways it can be wrong, each checked bit for bit:

1. The logits: the fused router walks two rows a threadgroup, the matvec one on
   an M5 (`out_dim <= 1024`): a different K walk or reduction tree moves a
   logit.
2. The selection: the 512-wide network shared out over 256 threads, a pair
   taken twice or skipped; ties (equal scores, from equal router rows) must go
   to the lower index as the bitonic kernel sends them.
3. The weights: the sum in the chosen order, read from threadgroup memory where
   the kernel reads its probabilities back from device memory.
4. The probabilities: every expert's written, nothing past `n_expert`.
5. The mid: the shared cohorts without roundings against the shared kernel.
6. A stale count: the last router threadgroup resets the completion counter; a
   second call, and calls with other expert counts, must select afresh.
7. The network's widths: 256 experts (a 256-wide network), GLM-5.3's 288 and
   512 (the 512-wide one), eight and six used.
8. A write past an output: ids, weights and probabilities poisoned past their
   counts, still poison after the call.

And the router's verify rows (2-8) from the 16-bit copy
(`ds4_gpu_matmul_bf16w_rows_tensor`, GLM-5.3's `DS4_METAL_GLM_ROUTER_ROWS_BF16`)
against the F32 rows GLM-5.3 runs (`ds4_gpu_matmul_f32_rows_exact_tensor`) and
against one-row calls of each row, bit for bit:

9. A row's K walk or reduction that is not the one-row matvec's, at 288, 256
   and 512 experts.
10. A row read or written at another row's offset: every row compared, outputs
    poisoned.

Then it times a call: the three dispatches against the one, the router's and
the shared expert's weights fresh each call (16 copies in turn), A B B A over 9
rounds, the medians.

### `test_core_router_sort.c` (`make test-core-router-sort`)

The sqrt-softplus router's top-6 over 257-512 experts (DeepSeek V4.1's 384)
sorted in registers (`ds4_core_router_sort_regs`, `core/core_moe.metal`: the
512-wide bitonic network's same compare-exchanges, within a SIMD group by
shuffle and across groups through two alternating threadgroup banks) against
the same network over threadgroup memory (the default; the register form is
`DS4_METAL_ROUTER_SORT_REGS=1`). Meant to be exact. No model. Both
callers of the body: the 512-thread select (`kernel_core_router_select_weights_one_wide`,
one token through `ds4_gpu_router_select_tensor`, and 1-8 rows a dispatch
through `ds4_gpu_router_select_rows_tensor`, the DSpark verify's rows) and the
256-thread select in the last router threadgroup of the router + shared mid
dispatch (F32 and BF16 routers, with the FFN seam's mix and without, 5120 ->
384, the shared mid 2304). The ways it can be wrong, each checked bit for bit
with every output poisoned with NaN first:

1. A compare-exchange taken the other way: ties (quantized logits, every
   seventh expert equal at the top, all experts equal, router rows repeated
   every ten experts) must leave the network in the order the threadgroup
   network leaves it, ids and weights alike.
2. The padding: 260 experts (252 pads in the network), 384 and 512 (none).
3. A bank read before every thread wrote it, or written while another still
   reads it: each cross-group stage at 32, 64, 128 and 256 apart.
4. The two elements a thread holds at 256 threads, compared within the thread
   at 256 apart.
5. A row of a rows dispatch read or written at another's offset: 1-8 rows,
   each row its own logits pattern, nothing past the rows written.
6. The probabilities, the mid and the seam's mix and split moved: compared
   whole.

Then it times both arms A B B A over 9 rounds (medians and quartiles): the
BF16 router + shared mid + seam dispatch at one token, and the select alone
at 1, 4 and 8 rows.

### `test_core_bf16w_rows.c` (`make test-core-bf16w-rows`)

The core's BF16 router matvec over 1 to 8 rows (`ds4_gpu_matmul_bf16w_rows_tensor`, its rows on
`kernel_mul_mv_bf16w_f32_4_rows`) against the same matvec one row at a time (`ds4_gpu_matmul_bf16w_tensor`),
at the router shapes that reach it by default: GLM-5.3 Flash's 4096 -> 288 (its verify window, prefill and
session batch, `DS4_METAL_GLM_ROUTER_ROWS_BF16` on unless set to 0), Qwen3.8 Flash's 2560 -> 512 (every 2-8
row pass of its narrowed router, `DS4_QWEN4_ROUTER_ROWS16` on unless set to 0) and V4.1's 5120 -> 384 (its
session batch, DSpark verify, pipeline-stage verify and short-prefill rows). Muse Spark's rows step
(on unless `DS4_METAL_MUSE_BATCH_ROWS=0`) reaches the same kernel through `ds4_gpu_matmul_narrow_rows_exact_tensor`, its
shape held by `test-muse-batch-rows`; DeepSeek V4 does not call it. Both outputs are
poisoned with NaN first, so a row written past the rows asked shows too; the first word that differs is
printed as `FAIL` with both bits. It runs on any tree whose `ds4_gpu.h` has those two calls, so the same
file reads main's rows kernel and a change's.

### `test_deepseek41_batch_rows.c` (`make test-deepseek41-batch-rows`)

V4.1's session batch rows against each session's own one-row step, at the
file's shapes and no model: 2 to 8 sessions at unrelated positions
(from 20,001 in steps of 997, so the ratio-2 publish lands on every other row
and the candidate blocks number past 2,048), every output and scratch poisoned
with NaN first, the first word that differs printed as `FAIL` with its got and
want bits. The ways it can be wrong, each compared word for word:

1. The Engram layers (1 and 14): the projection's E4M3 rows form summing in
   another order than its one-row matvec, the add's rows reading another
   row's KV, the seam after it taking another row's previous pre: the
   residual, the projection, and the seam's mix, x, norm and split against
   `ds41_graph_before_attention` a row at a time. Each session holds its own
   copy of the Engram norms, as each session's graph does, and the rows read
   the first row's.
2. The indexer's query and weights and the compressor's kv and score made over
   the rows: the query's rope at another row's position
   (`ds4_gpu_dsv41_rope_rows_at`), a matvec's rows form parting from its one
   row, a publish that still runs its own projection over the rows' values;
   at layers 2 (ratio 2), 20 (ratio 1, the candidate blocks) and 24 (masked
   by layer 20's blocks): the projections, the latent, the index key, the
   scores, the block scores, picks and mask, the selected rows, the pool's
   state and both caches against `ds41_attention_select` a row at a time.
3. The read-once matvecs at every row count the batch can send, 1 to 8,
   through the entry the batch calls (`ds4_gpu_matmul_narrow_rows_tensor`):
   the E4M3 rows at the Engram's 6144 -> 25600 and the indexer's query
   (`ds4_gpu_matmul_e4m3b_rows_tensor` picks its form; `SHARED_GPU_LAYER.md`
   names them) and the router's BF16 rows (`kernel_mul_mv_bf16w_f32_4_rows`,
   5120 -> 384) against their one-row kernels a row at a time. A per-count
   kernel parted at 8 rows of the Engram and matched at 2-4 (the M5 Max, 2026-10-31), so
   no count is taken on trust.
4. Each session's attention replayed from its own tape
   (`ds41_attention_taped`): a row's dispatch reading another row's scratch
   (every row past the first has its tape slot's), a blit run ahead of the
   tape, a step of one row run before the step it reads: at layers 0
   (window only), 2 (ratio 2: the pair pool on odd rows, the kept even row
   on even ones), 3 and 21 (selected by the layer before), 20 (ratio 1, the
   latent copied over the rows before recording, the candidate blocks) and 24
   (masked by them), over two steps so each row's pool state and window carry:
   the roped query and KV, the window, the heads, the selected rows, the
   indexer's and compressor's outputs and both caches against
   `ds41_attention` a row at a time, each session's window and compressed
   cache filled first.
5. The switches, each arm on the same weights and sessions as the batch
   checks: without a switch the Engram rows and the tapes are taken; with
   `DS4_METAL_DISABLE_V41_BATCH_ROWS=1` (`--opt-out`) a batch of sessions'
   Engram rows and the tapes are refused, while one session's rows (one copy
   of the norms, as the DSpark verify has) still take the Engram rows and
   refuse the selection's rows (`ds41_select_rows`, one window); with
   `DS4_METAL_DISABLE_V41_BATCH_TAPES=1` (`--tapes-off`) the tapes alone are
   refused.
6. The step's one-dispatch stages, off unless `DS4_METAL_V41_ROWS_<STEP>=1`
   (the recipe sets all four for the runs above; `--rows-off`, run without
   them, checks that each stage is then off and runs every check of items 1-4
   again with the front, publish and heads on each session's tape, the path
   that ships): the tokens'
   embedding of distinct sessions (`ds4_gpu_embed_tokens_hc_tensor`, stage
   `EMBED`) against `ds4_gpu_embed_token_hc_tensor` a row at a time, 1-8 rows,
   each row a different token, the outputs poisoned first. The front
   (`ds41_front_rows`, stage `FRONT`: each row's rope and FP8 store into its
   own session's window in one dispatch) runs inside item 4's attention check
   ahead of the tapes, so every compared window, query and KV went through it;
   the first rows sit at positions 100 and 900 (below one window and below
   1,024), rows 3 and 5 at 500 and 499 (one key count at a ratio-2 layer,
   out of batch order), the rest from 20,001 up, so the rows have different
   window fill and compressed-row counts in the same step. The heads
   (`ds41_heads_rows`, stage `HEADS`: the KV stage and gather, flash and
   reduce with the back, one stage dispatch, one flash dispatch a key count
   and one reduce for every session) run after the tapes at every layer with
   compressed rows, and the check asserts every row with a compressed row was
   taken there and none at layer 0; the printed count is the most flash
   dispatches a layer took. Three more batches give the heads' rows form a
   partial map: two sessions with the second at its first token (one row in
   the map at a ratio-2 layer), six with rows 1, 3 and 4 at their first token
   (the map is rows 0, 2 and 5), and four past 20,000 with row 2 at its first
   token; the rows left out keep their tape's raw-window heads, and every row
   is compared with its session alone. At layer 2 the session at its first
   token has no compressed row and the one-row step computes no index query
   for it, so the batch's selection rows form (`ds41_select_rows`) refuses
   the layer and each row runs its own step, which the check asserts.
   The publish (`ds41_publish_rows`, stage `PUBLISH`: pair pooling or keep,
   norm, index key, rope and pack into each session's own caches) runs ahead
   of the tapes at layers 2 and 20; over the two steps every row meets both
   parities at layer 2 (the rows sit at odd and even positions in the same
   step), and the pool state, caches, latent and index key are compared.

### `test_deepseek4_batch_rows.c` (`make test-deepseek4-batch-rows`)

DeepSeek V4's session rows (`metal_graph_session_rows_step`): each stage that
reads a large weight over every session's row at once, through its decode rows
form, against that stage's one-row call for each row in turn. No model: Q8_0
weights drawn at random, every block its own scale, inputs with whole
mantissas, at V4 Flash's and V4 Pro's shapes, 1, 2, 3, 4 and 8 rows, every
output poisoned with NaN first and compared word for word. The ways it can be
wrong, each checked:

1. A row's K walk, simdgroup count or reduction that is not the one-row
   kernel's: q_a, kv, q_b and the output head through
   `ds4_gpu_matmul_q8_0_decode_rows_exact_tensor` against
   `ds4_gpu_matmul_q8_0_tensor` one row at a time (the head past 65,536
   outputs, where both take eight simdgroups).
2. The attention output a: a group's heads or low rows read or written at
   another row's offset (`ds4_gpu_attention_output_low_q8_decode_rows_tensor`
   against `ds4_gpu_attention_output_low_q8_tensor`).
3. The attention output b and its HC expand: a row's residual, post weights,
   combination or block taken from another row
   (`ds4_gpu_matmul_q8_0_hc_expand_decode_rows_tensor`; the vector-HC kernel on
   an M5, the plain one elsewhere, as one row picks; run a second time with
   `DS4_METAL_DISABLE_M5_Q8_HC_VEC=1`, so an M5 holds the plain kernel's rows
   form to its one-row kernel too).
4. The shared expert: gate, up and SwiGLU
   (`ds4_gpu_shared_gate_up_swiglu_q8_0_decode_rows_tensor`), and the down
   projection with its routed add and HC expand
   (`ds4_gpu_shared_down_hc_expand_decode_rows_tensor`).
5. A write past the rows: the row after the last still poison.
6. A non-finite output from the one-row calls, which would make two equal
   NaNs pass.

The whole step, batched sessions against each alone at the same positions, is
`make test-metal-session-batch` with a V4 file (`DS4_TEST_SESSION_COUNT`).

### `test_deepseek41_cli.c` (built by `make tests/test_deepseek41_cli`)

No generation: it exercises the actual CLI transcript updater with the V4.1
fixture.

### `test_deepseek41_gguf.c` (`make test-deepseek41-gguf`)

Header-only sparse fixtures: no real model and no GPU allocation.

### `test_deepseek41_graph.c` (`make test-deepseek41-admission`, which runs it with `--batch-admission`; `make test-deepseek41-sweep-copies`)

The bounded SSD graph bring-up. Run it only on a dedicated Metal test host.
With `MODEL --pipeline-prefill PROMPT` it prefills the same prompt twice on a
resident model (no SSD streaming), once with
`DS4_METAL_DISABLE_V41_PREFILL_PIPELINE=1` and once without, and requires the
state and the logits equal byte for byte, printing both rates.

With the matched DSpark model, `--batch-admission` also exercises 9, 15 and
16 independent greedy windows. It compares the packed target's full logits
after each accepted token with scalar replay, and checks the first rejected
proposal against the scalar winner and the caller's limit. A failed Engram
read after an earlier group completed must invalidate every member; the same
sessions must accept a fresh prompt and run ordinary and packed decode again.

`make test-deepseek41-sweep-copies` needs no model: it runs the prefill sweep's
own copy helpers at V4.1's shape against the copies they replace.
`--window-rows`: `ds41_window_store` (a run of KV rows into a layer's 128-row
window ring in at most two copies) against one copy a row, for runs of 1-2,048
rows at positions that start, end and wrap anywhere in the ring (0, 127, 128,
7,813, ...); the whole ring and a guard after it compared byte for byte from a
poisoned start, so a row stored in the wrong slot, a slot a row at a time would
have overwritten later, or a write past the ring fails it.

### `test_deepseek41_metal.c` (`make test-deepseek41-metal`)

Its checks run inside one command batch, as the graph runs it.

**Distinct sessions' attention in one stage** (`--attn-sessions`, run by the
target after the default arm): `ds4_gpu_attention_decode_heads_gather_sessions_tensor`
against `ds4_gpu_attention_decode_heads_gather_tensor` a row at a time, the
V4.1 back in both reduces, word for word, outputs poisoned. 2-8 sessions, each
its own window, compressed cache (f32 and packed) and picked ids, at positions
60 to 70,000 (key counts 91 to 640, with and without a pad), rows in and out of
batch order so the query copy for a scattered group runs. Partial maps: one
row of a one-row batch, row 1 alone of two, rows 0, 2 and 5 of six, and rows
1, 4 and 7 of eight (long contexts beside rows left out as at their first
token); rows outside the map must stay poisoned. A mismatch prints a `FAIL`
line naming the map, and every arm of the binary prints `FAIL V4.1 Metal
<arm>` when it exits 1.

**A producer's own BF16 store** (`ds4_gpu_core_store_bf16_begin` and
`ds4_gpu_core_store_bf16_end`, the prelude's `ds4_store_value`) in place of a
separate rounding pass after it. The ways it can be wrong, each checked against
the producer followed by `ds4_gpu_core_quantize` (BF16), bit for bit, the output
poisoned first:

1. The rounding itself: ties to even both ways, negatives, a value that rounds
   to infinity, infinities, NaN, zeros of both signs, denormals (an add of zero
   carries each through the add kernel's store).
2. The specialised pipeline computing something else before its store: every
   V4.1 one-row producer at its real widths -- the Q8_0 matvecs (5120->2304,
   2304->5120, 8192->5120, 5120->1024, 5120->512), the norm at 5120, 1024 and
   512 and in place, the HC weighted sum and split sum, the HC expand, SwiGLU
   with its clamp, the add.
3. Part of an output rounded: a wrapper that takes the bracket but leaves rows
   of its output plain (every element compared, not a sample).
4. The bracket leaking: the same producer called after `_end` must store the
   float it computed (equal to a plain run, and not the rounded one).
5. The bracket said taken when it was not, or the reverse: the caller then
   skips a rounding or runs one twice; (1)-(3) catch the first, and each
   producer's answer is printed so a wrapper that stopped taking it shows.

**Decode's top-k selected in one threadgroup a row**
(`kernel_argsort_select_f32_i32_desc`), against the rank kernel it replaces. The
ways it can be wrong:

1. A floor above the k-th value (a run counted that does not hold q + 1
   entries, the m of a place wrong, a short last run read past its end): an
   entry of the top k dropped, so a place nobody writes -- every output poisoned
   first and compared with the rank kernel's and with the merges'
   (`DS4_METAL_DISABLE_TOPK_RANK`), every index in its place.
2. Ties ordered differently: values with many exact ties (i % 7, FP4 values,
   one constant, +-0) straddling the k-th place and run edges.
3. The patterns a real layer makes: random, the sparse rows a block mask leaves
   (-inf but for chosen blocks of eight), the top all in the last run or the
   first, a few finite entries among -inf, +-inf entries.
4. The survivors past the threadgroup's 2,048 (a constant row, i % 7, a few
   finite among -inf at k = 1,024): read from the runs, the same answer.
5. The floor and the sort parting on values the GPU's compare may flush:
   subnormals of both signs among +-0 straddling the k-th place, and positive
   subnormals between finite entries. The runs are sorted by the float
   compare, so the floor's count and its search use that compare too, never
   the floor's bit key (MSL 8.1: subnormal inputs may be flushed to zero).

Then the time with and without the selection at 64K and 128K.

**The prefill's indexed attention** (`ds4_gpu_attention_indexed_mixed_batch_heads_tensor`, both DeepSeek
families) on its three kernels: heads8 (quality mode), the heads16 dual kernel and the tensor-unit kernel
(`kernel_core_indexed_mixed_attention_nax`, sixteen or more rows on a machine with the tensor API, the default;
`DS4_METAL_V4_ATTN_NAX=0` runs the dual kernel, as the checks' dual arms set, and `DS4_METAL_DISABLE_ATTN_DUAL_M3=1`
keeps heads8 where there is no tensor API). `--tp-attention` and `--nax-attention` run one part alone. Every output poisoned
with NaN first. The ways it can be wrong:

1. The dual kernel computing something else than heads8: bit for bit at 2-2,048 rows, 64 heads and each TP
   half, on every machine (it now runs where there is no tensor API too).
2. A head, token, slot or dim of the tensor-unit kernel in the wrong place, or a slot read that should not
   be (a -1 id, an id past the visible rows, a window row before the raw window or across the ring's wrap,
   ring rows nobody wrote filled with NaN): every output within 2e-3 of its token-head row's largest heads8
   value, at 16-2,048 rows, starts 0 and 3,073 and 40,000, ratios 1, 2 and 4, 2,048 and 16,411 compressed
   rows in F32, F16, FP4 and FP4 split; the TP head counts 8, 24, 32, 40, 56 with nothing written past them.
3. Precision lost in the tensor units or the hi+lo halves of P: its fp64 RMS error over whole rows at
   most 1.25 times heads8's, both against the same half operands.
4. A race between tiles: two runs bit for bit, and some output differing from heads8 (the kernel ran).

Then the time of the three at 2,048 rows and 64 heads.

**The E4M3 matvec** (`kernel_mul_mv_e4m3b_f32_4`) against the F16 matvec it
stands in for, at V4.1's Engram projection (6144 -> 25600) and indexer q_b
(1280 -> 4096). The ways it can be wrong:

1. A weight decoded to another value (an exponent or a subnormal moved wrong, a
   sign lost, a block's scale misread): the weights are random E4M3 codes,
   subnormals and -0 among them, each 32 x 32 block a power of two from 2^-14
   to 2^-3, widened to F16 as the GGUF does; every output is compared bit for
   bit with the F16 matvec over the F16 weights.
2. A sum or a reduce ordered differently: the same comparison, many inputs.
3. A weight that is not code x scale packed anyway: one F16 value moved by an
   ulp must make the pack refuse.

Then each kernel's time at both shapes.

**The overlapped commit** (`ds4_gpu_end_commands_overlapped`,
`ds4_gpu_tensor_write_queued`), on which V4.1's prefill sweep commits each layer
chunk without waiting. The ways it can be wrong, each checked bit for bit on
sums of 4M floats:

1. A host write racing the batch in flight: a `ds4_gpu_tensor_write` right after
   the commit must wait for it, so the batch's sum is of the old input.
2. Two batches in flight: the batch before the last must be complete when the
   last is committed; its output is read without any wait.
3. A queued write out of place: written between two dispatches of one batch,
   the dispatch before sees the old bytes and the ones after (and the next
   batch) the new.

**The prefill's embedding in one gather** (`ds4_gpu_embed_tokens_hc_rows_tensor`,
`--embedding-rows` alone) against the row-at-a-time embedding the sweep ran
before (`ds4_gpu_embed_token_hc_tensor` per row into the row's view), both in
one command batch, at V4.1's shape (129,280 x 5,120 F16 table, four streams)
and every row count a chunk takes: 1-8, 127, 128, the 1,644 and 1,669-row
remainders, 2,047, 2,048, 4,095, 4,096, 8,191 and 8,192. The ways it can be
wrong:

1. A row taken from the wrong token or written to the wrong place: ids over
   the whole table (the first and last rows, repeats); every output float
   compared bit for bit with the row loop's and with the table's half widened
   on the CPU (any half pattern: subnormals, infinities, NaNs).
2. The caller's scratch read or written past its rows, or from the wrong
   offset: the scratch is a view one row into a poisoned buffer with a poisoned
   guard after it; output and guard poisoned too.
3. A scratch too small taken anyway: a view one float short must be refused.

Then each form's time at every count.

**The prefill's top-k of a 32-row index batch in one dispatch**
(`ds4_gpu_indexer_topk_rows_tensor`, `--topk-rows` alone) against the row-at-a-time
`ds4_gpu_indexer_topk_tensor` each row ran before, both in one command batch,
over every 32-row batch under 1,024 compressed rows of sweeps at ratios 1, 2
and 4 (chunk starts 0, 127, 300, 2,048 and 2,040; 2,048, 1,669, 4,096, 1,024,
1,000 and 64 rows). The ways it can be wrong:

1. Ties or NaN ordered differently: each row takes the sorting network of its
   own dispatch, so rows of tied scores (i % 7, one constant, +-0, subnormals
   with ties), NaNs among finite scores, -inf runs and +-inf are compared bit
   for bit, every place of the 512.
2. A score past a row's visible rows read: those hold 1e30, which would come
   first; every index must be under the row's visible count.
3. A place past min(visible, 512) written: outputs poisoned, with a guard.
4. A batch whose widest row needs a second threadgroup taken anyway: it must be
   refused with its output untouched.

Then each form's time over all the batches.

**The carry's block mask bounded to the prompt's blocks**
(`ds4_gpu_dsv41_carry_copy` with fewer columns than the row, `--carry-mask-bound`
alone), at a 128K context's row (16,384 blocks) and a 2,048-row chunk two rows
into the carry. The ways it can be wrong:

1. A carried block packed or unpacked wrong: every word stored compared with
   the mask packed on the CPU, every block loaded with the mask, at bounds of
   32, 992 (a 7,813-row prompt's), 1,024, 4,096 and 16,352 blocks.
2. A block past the bound written on either side: the carry starts from other
   words and the plain rows from a poison; both must be unchanged there, and
   the rows before and after the chunk in the carry too.
3. A reader reading past the bound: the candidate filter, in its rows form and
   its one-row form, over the last 32 rows of a 7,813-row prompt at ratios 1,
   2 and 4, must give the same bits with the mask past the bound poisoned as
   with it clean.

`check_compact_carry` also checks the column count's refusals: none, more
than the row, and a partial count of a BF16 row or of a mask row off a
32-block word.

**A norm's half copy for the matmuls after it**
(`ds4_gpu_rms_norm_weight_rows_half_tensor` inside the BF16 store bracket,
`kernel_rms_norm_mul_f32_4_rbf16_h`; `--norm-half` alone), at V4.1's attention
norm (5,120) and q_a norm (1,280, in place), rows 1, 2, 8, 33, 127, 1,669,
2,048, 4,096 and 8,192. The ways it can be wrong:

1. The float rows rounded otherwise than the plain norm's `_rbf16` store:
   compared bit for bit with it.
2. A half that is not (half) of the stored float, the conversion the matmul
   ran: every half compared with the CPU's nearest-even conversion of the
   float, among them floats that overflow half to infinity and ones that
   land on half subnormals (both must occur); a guard after each output.
3. The matmul reading the half copy differently from its own conversion: q_a
   (5120 -> 1280), kv (5120 -> 512) and q_b (1280 -> 4096), Q8_0, every
   output bit for bit with and without `ds4_gpu_core_mm_rows_have_half`.
4. The half copy not read at all (the check above then proves nothing): at the
   row counts the core matmul takes (whole 32-row groups, or 192 rows and
   more), a half copy of zeros declared must change the output. Under 32 rows
   and at 33-191 rows off a 32-row group the Q8_0 matmul runs the matvec
   kernels, which read the floats, so there only (3) is checked.
**A held round's embedding** (`--held-embed`): a held V4.1 verify cannot bake
its tokens into the embedding kernel's arguments, so it gathers them from the
token buffer the take stages (`ds4_gpu_embed_tokens_hc_tensor`) where the serial
verify embeds one row at a time (`ds4_gpu_embed_token_hc_tensor`). At 5120 x 4
streams and 1-8 rows, the first and last vocabulary rows among the tokens and a
negative zero and a subnormal in the table, every output word of the gather
must be the one-row calls' bits and every word past the rows the NaN poison.

**The routed stage's time a row** (last in the default run, and after
`--routed-spair-rows`'s check): the session batch's routed pair carrying the
shared down (`ds4_gpu_routed_moe_shared_down_q8_0_rows_next`, then
`ds4_gpu_routed_moe_rows_tensor` in the BF16 store bracket) at 1, 2, 4 and 8
rows against decode's one-row calls, over 384 experts at the file's shapes
(IQ2_XXS gate and up, Q2_K down, 5120 x 2304; random weights), the selection
written directly as `same` (row 0's experts in every row), `disjoint` and
`random` (the checks' draw, with how many distinct experts it gave), each of a
measurement's ten calls moving every id 38 places on, so successive calls
read mostly other experts as successive layers do, after a line giving the
bytes one row's six experts and the shared down occupy.

### `test_deepseek41_pipeline.c` (`make test-deepseek41-pipeline`)

V4.1 pipeline stages against the same layers run as one stage. A pipeline
splits the model where a cache owner begins, and each stage hands the next its
rows. Nothing about that may change a number: layers a..c run as one stage and
as a..b-1 then b..c must give the same rows, bit for bit, for prefill and for
decode, and every compared value must be finite. The engine gives no hidden
rows from a slice that ends at the model's last layer, so there the last row's
logits are compared. The ways it can fail, each of which this shows:

- the handoff drops state the next layer reads (V4.1 mixes each layer's
  residual with the mixer the layer before it computed, not its own), so the
  second stage's first layer diverges at once;
- a stage reads a cache another stage owns, so rows diverge as soon as a
  position has compressed keys to read (from the second token on);
- Engram rows are read by the wrong stage, or a stage's hash history does not
  advance with tokens it does not embed, so layers 1 and 14 diverge;
- a wide sweep's first layer is not seeded from the previous stage, so every
  chunk after the first diverges;
- decode after prefill does not continue from the stage's own state, so the
  decode rows diverge although the prefill rows matched;
- selection state at a stage's first layer differs from what the whole range
  had there, so the index layers diverge;
- rows are packed at the wrong stride, so every row after the first diverges;
- the slice evaluator's chunking leaves a stage at the wrong position, so the
  next chunk is refused with a position mismatch;
- a stage's saved KV shard leaves out state decode reads (a window row, an
  owner's compressed or indexer rows, the pair still being pooled), or restores
  it to the wrong place, or does not restore the Engram history, so decode from
  a restored pair of stages diverges from the run that never stopped -- which
  is how a prompt cache brought back a different model.

Decode therefore runs from a pair of stage sessions restored from the shards
the live pair saved after the long prefill, not from the live pair.

It needs the real model file and only the layers named, which must be a range a
stage can hold (the engine refuses any other at open): `0 2 7` maps eight layers
and the embedding (about 60 GiB), `8 14 19` twelve (about 88 GiB). A range that
does not begin at layer 0 starts from a fixed pseudo-random activation, the same
one for both runs.

```
tests/test_deepseek41_pipeline MODEL START CUT END [REPORT]
```

`REPORT`, when given, is written with one line per phase and the verdict.

### `test_deepseek41_prefill.c` (built by `make tests/test_deepseek41_prefill`, run by hand)

Its model checks run only on dedicated GPU hosts with enough memory.

### `test_engine_mgpu_placement.c` (`make test`)

The placement-classification regression. It exercises the engine-side classify
path (`tensor_to_entry`, `engine_compute_entry_bytes`,
`engine_classify_multi_tier`) through the public helpers that `DS4_TEST_HOOKS`
gates, so it links only against an engine built with `-DDS4_TEST_HOOKS`, which
its make rule adds. Scenarios:

1. NULL config: a no-op, `multi_tier == 0`, `n_entries == 0`.
2. Tensor classifier: bounded `ds4_str` parsing (no NUL).
3. Forced multi-tier no-CPU placement: 2 GPUs, both budgets force a transition
   without CPU spill. `multi_tier == 1`, monotonic, both tiers used.
4. CPU-spill placement: 2 GPUs with tiny budgets so some layers spill.
   `multi_tier == 1` and at least one `DS4_LAYER_PACK_CPU` entry.
5. GLM compact-cache accounting: ordinary, indexed, and NextN layers.
6. GLM batched-session placement scales independent cache allocations.

### `test_glm53_bf16_mm.c` (`make test-glm53-bf16-mm`)

The GLM-5.3 BF16 matmul: the vision encoders' tensor-op path
(`ds4_gpu_core_vision_matmul_bf16`) and the simdgroup kernel every other caller
keeps, both against an fp64 reference.

`ds4_gpu_core_matmul_bf16` takes 9 rows and more through a matmul kernel: the
KDA gate, beta and indexer projections and the HC fn of GLM-5.3 Flash, and every
matrix of the GLM-5.3 and DeepSeek V4 vision encoders. In the encoders, rows in
whole groups of 32 run the direct-RHS TensorOps GEMM and the remainder the
simdgroup kernel, except narrow outputs (under 1024 rows), which run whole on
the simdgroup kernel when there is a remainder.

The ways it can be wrong, each checked:

1. A row computed from the wrong weights or input (an index or stride error in
   either kernel or in the split between them): every checked output of every
   shape against fp64, at the row counts the app runs (9-33 at the edges of the
   32-row groups, 64, a 901-row tail chunk, a 2,500-row cold-checkpoint chunk,
   2,048 and 4,096-row chunks).
2. The remainder rows lost, or written from the aligned part's views: the last
   40 rows of every case are always among those checked.
3. Rows or columns left unwritten: the output is filled with a NaN poison
   first, so any element nobody wrote fails the fp64 comparison.
4. Writes past the output: a sentinel after it must survive.
   The single-projection fallback is held to the same fp64 and sentinel checks
   at one and nine rows under each BF16 wide, multi or split-K disable.
5. The tensor path never running, so every check tests the simdgroup kernel
   twice: on a wide shape its rounding differs, so the two outputs must differ
   in some bit.
6. The narrow-output rule not holding: a narrow shape with a remainder must
   give the simdgroup kernel's bits exactly.
7. Text callers keeping the simdgroup kernel when told to
   (`DS4_GLM53_BF16_CORE=0`): two calls of `ds4_gpu_core_matmul_bf16` give the
   same bits.
8. Text prefill not taking the tensor path by default: without the switch, the
   text call and the vision call give the same bits in every case. With 5
   checked under the switch, that is the text default running the tensor
   kernel, not the vision path falling back.
9. As the engine ships (`DS4_GLM53_BF16_NARROW_CORE`), a text call whose rows
   are not whole 32-row groups taking the core for them and its tail for the
   rest: where the vision call keeps the simdgroup kernel for those rows (a
   narrow output's whole call, a wide one's remainder), the two must part in
   some bit, and agree everywhere else.
10. The prefill router (`ds4_gpu_glm53_router_weights_bf16_prepare` and
    `ds4_gpu_glm53_router_matmul_bf16_prepared`: an F32 4096 x 288 matrix as a
    BF16 slab, padded to 320 rows under the switch) against fp64 at every row
    count, with the poison and the sentinel; against
    `ds4_gpu_core_matmul_bf16` on the same BF16 matrix (288 wide, so the
    simdgroup kernel): the same bits without the switch and under 32 rows, some
    bit apart from 32 rows with it.

The switches are read once a process, so `make test-glm53-bf16-mm` runs the
program three times: with `DS4_GLM53_BF16_CORE=0` (checks 1-7, 10), as the
engine ships (1-4, 9, 10), and with `DS4_GLM53_BF16_NARROW_CORE=0` (1-4, 8, 10).

### `test_glm53_bf16_mv.c` (`make test-glm53-bf16-mv`)

The GLM-5.3 BF16 decode matvec: the wide kernel against an fp64 reference.

The BF16 tensors of GLM-5.3 Flash (the KDA q/k/v/output projections, the output
head, the small gate and indexer projections) are read by
`ds4_gpu_core_matmul_bf16` for every decoded token, and on the Q4 file they are
more bytes per token than every routed expert together. The wide kernel loads
eight BF16 weights per lane and applies each loaded weight to every token of the
call, where the original loads one per lane and reads the whole matrix again for
each token.

The ways it can be wrong, each checked:

1. A row computed from the wrong weights or the wrong input: an indexing error
   in the row, lane or token stride. Caught by comparing every output of every
   model shape against fp64, for 1..8 tokens.
2. A tail lost or read past: an input width that is not a multiple of the 256
   values one simdgroup covers per step (128, 136, 1544).
3. Rows past the end written or left unwritten: output counts that do not
   divide by the rows a simdgroup or a threadgroup owns (3, 5, 24, 154880). A
   sentinel after the output must survive.
4. Tokens mixed up: token t's output computed from token u's input, or a token
   slot beyond `n_rows` written. Each token has its own input.
5. A vector load from an address it cannot make: an input width that is not a
   multiple of eight, or weights that do not start on a 16-byte boundary. Both
   must take the original kernel and still be right.
6. A NaN weight swallowed or spread: the row that holds it is NaN, the others
   are not.
7. The rollback not rolling back: `DS4_METAL_DISABLE_GLM53_BF16_MV_WIDE=1` must
   give the original kernel, which is checked by the same comparisons.
8. The wide kernel never running, so every check above tests the original: its
   summation order differs, so on a wide shape the two must differ in some bit
   while both are within tolerance.
9. The split-K kernel for narrow outputs (a whole threadgroup per row, its
   simdgroups each summing a share of the row) never running, or its partial
   sums combined wrongly: `hc_attn_fn`'s 16384 -> 24 must differ in some bit
   from the same call with `DS4_METAL_DISABLE_GLM53_BF16_MV_SPLITK=1`, which
   gives the wide kernel, and every narrow shape above is checked against fp64
   like the rest.

`--bench` times both kernels at the model's three large shapes.

### `test_glm_attention.c` (`make test-glm-attention`)

Three checks of a verify block's rows, two bit for bit against the one-row
call on each row and one against the whole call under a tensor rank's head
range, the outputs poisoned first, on varied data; and the selection's range
fill.

**In one dispatch of the unsplit decode kernel**
(`ds4_gpu_glm_attention_indexed_decode_rows_typed_tensor`). The ways it can be
wrong: a row reading another row's q or qk_low, or writing another row's heads
(the row strides); a row seeing the wrong count of the selection (its count is
the first row's plus its index); the threadgroup scratch sized for the first
row's count rather than the last's (a long row's scores overrun into its lora
sum); and a row's sums taken in another order than the one-row dispatch's (each
threadgroup must be that dispatch's head). Counts 1 to 512 (decode's unsplit
range), one to eight rows.

**Through decode's split in one dispatch**
(`ds4_gpu_glm_attention_indexed_decode_split_rows_typed_tensor`), against each
row's one-row split call. The ways it can be wrong: a row running the first
row's block count, not its own (a block past its count still writing a partial,
or the reduce summing one more or one fewer); a row's partials read at another
row's stride (the stride is the last row's blocks, decode's own is its count's);
a row's last block taking the first row's end (its count is the first's plus its
index); the reduce over a row's blocks taken otherwise than the one-row
reduce's. Counts 513 to 2051 (decode's split range below GLM-5.3's dense
limit), 1-8 rows that keep one block size and none at 2048 (the caller's rule),
rope 64 and 0.

**The split under a tensor rank's head range**
(`ds4_gpu_glm_attention_indexed_rows_split_tensor`, the verify's, and
`ds4_gpu_glm_attention_indexed_decode_split_rows_typed_tensor`), with
`ds4_gpu_tp_set_attn_head_split` naming heads 0-7, 8-23, 24-31, 8-31, 16-31
and all 32 of 32, against the same call with no range. A rank of a tensor
world keeps only its heads' output (its output projection reads its own K
slice), so the ways it can be wrong are: a head inside the range computed from
another head's q or qk_low (the base applied twice, or to only one of the
partial and the reduce); a head outside the range still computed and written
(the range ignored, which was the kernel before 2026-11-03: every rank ran all
64 heads); the dispatch one group short or long; and the reduce16 variant
(2,048 selected, 16 blocks of 128, 256 values) missing the base. Each rank's
heads must be the whole call's bits, every other head still its poison, the
heads output and the partials poisoned first; rows 1, 3 and 8, 1,000 and 2,048
selected for the verify, 600, 1,500 and 2,040 for decode's, rope 64 and 0.

**The value projection's half rows**
(`kernel_glm_value_project_q8_0_batch_heads_mma_half`), which the attention's
output projection reads instead of converting the heads again: 32, 77, 256
and 1,056 tokens (whole and partial 32-token tiles) over 64 heads of 512 ->
256 Q8_0, against the kernel without them. The floats must be the old
kernel's bit for bit, every half `(half)` of its float, the floats poisoned
with NaN first and the halves with a sentinel past the last, which must
survive.
**The selection's range fill** (`ds4_gpu_glm_fill_selected_range_tensor`),
which the MTP draft's dense attention takes its slots from: the slots
`first .. first + n - 1` at n of 8,192, 32,768 and 65,536 and first 0, 17 and
4,096, every slot poisoned first and the poison after the last kept.

### `test_glm_attn_nax.c` (`make test-glm-attn-nax`)

GLM indexed prefill attention on the M5 tensor units, against the simdgroup
kernel it replaces.

Each query token attends, per head, to its own selected rows of the shared
512-wide latent cache: `S = (q . kv) * scale` over the selection, an online
softmax, `O = sum p * kv`, written as `lora_out[token][head][512]`. The tensor
version gives a threadgroup one token and sixteen heads, splits the 512 dims
over four simdgroups that add their partial scores, walks the selection 32 keys
a step, and keeps O in cooperative tensors. Query and P enter the tensor ops as
half, as the expert and Qwen attention tiles do.

The ways it can be wrong, each checked against the simdgroup kernel
(`DS4_METAL_DISABLE_GLM_ATTN_NAX=1`):

1. A head, token or latent dim written to the wrong place: the slot layout maps
   lanes to rows, columns and dims; every output is compared.
2. The four simdgroups' partial scores added wrongly or not at all: each score
   depends on all 512 dims, so a missing quarter moves the softmax.
3. Selection slots past the end leaking in: counts that are not a multiple of
   the 32-key step (300, 17).
4. The running maximum rescale wrong: random scores raise the maximum
   mid-selection on most rows.
5. The tensor kernel never running: some bit must differ from the simdgroup
   kernel, which sums in a different order.
6. A shape it does not handle taken anyway: 24 heads (not a multiple of 16)
   must still be right, on the simdgroup kernel.
7. Padding read as data: the prefill's selections end in `UINT32_MAX` padding
   and go through the entry point that does not promise valid rows; padded and
   past-the-cache rows must be masked, not attended.
8. The dense causal mode seeing the wrong rows: token t of a batch at pos0 sees
   rows `0 .. min(n_selected, pos0 + t + 1) - 1`, so a mask off by one or a
   missing upper bound moves every row's softmax; checked against the causal
   simdgroup kernel at a pos0 inside a 32-key step, an MTP pair, and a batch
   that ends exactly at `n_selected`.

Tolerance: each output within 2e-3 of its token-head row's largest magnitude,
the half rounding of the query and of P.

### `test_glm_batch_ffn.c` (`make test-glm-batch-ffn`)

GLM-5.3 Flash's batch FFN (`glm_graph_encode_ffn_batch` in
`models/glm53/ds4_glm53.c`) in two modes, the graph's `session_batch_rows` set
as the native session batch sets it and `dflash_verify` set as a verify block
sets it, against each row's one-row FFN (`glm_graph_encode_sparse_ffn_one`, as
decode calls it), at the file's shapes: 4096 in, 288 experts in Q4_K at full
size, eight used, a 2048-wide shared expert in Q8_0, the router held in 16 bits
(`ds4_gpu_glm53_router_weights_bf16_prepare` over an F32 router whose values
are 16-bit exact, as the file's are). No model; random weights. Both modes run
router, selection and shared mid of every row in one dispatch
(`kernel_core_router_bf16w_shared_mid_sigmoid_select_rows`); the row alone runs
decode's one-row fused router. Checked word for word on 2 to 8 rows,
three inputs each, every output poisoned with NaN first: the router's logits
and probabilities, the chosen experts and their weights, the shared expert's
mid, the routed experts' sum, the shared expert's down and the FFN's output;
the rows after the last must keep the poison. Each case also prints how many
words the old kernels differ from each row alone, without failing on it: the
session batch's (the prefill's tensor router, the batched select and shared
expert) and a verify block's (the default, with `DS4_METAL_GLM_VERIFY_FUSED=1` the fused one).
Then the time of one layer's FFN at 1, 2, 3, 4 and 8 rows: each row's one-row
FFN, and for each mode its old kernels and the fused rows.
Then the routed experts alone, the session batch's
(`glm_graph_routed_moe_batch_dispatch` with `session_batch_rows` set) at 1, 2,
4, 8 and 16 rows against decode's one-row call
(`glm_graph_routed_moe_one_dispatch`), the selection written directly as `same`
(row 0's experts in every row), `disjoint` and `random` (each row's one-row
router on the random inputs, with how many distinct experts it gave), each of
a measurement's ten calls moving every id 28 places on, so successive calls
read mostly other experts as successive layers do, after a line giving the
bytes one row's eight experts occupy.

Then the same layer with the Q2 file's experts, IQ2_XXS gate and up and a Q2_K
down, where one-row decode takes no fused router: it projects the router with
the 16-bit one-row matvec (`ds4_gpu_glm53_router_matvec_bf16_prepared`,
`kernel_mul_mv_bf16w_f32_4`), selects with `kernel_core_router_sigmoid_select`,
runs the shared expert's gate, up and SwiGLU and its down beside the routed
experts (`ds4_gpu_parallel_ffn_start`: `kernel_core_shared_gate_up_swiglu_q8_0`,
`kernel_mul_mv_q8_0_f32`) and the routed experts on the generic one-row path.
The batched sessions' arm must give every row those bits, at 1 to 16 rows,
three inputs each, outputs poisoned; every output is held past eight rows too,
since each call the arm makes past eight is the one it makes below. The ways
it can be wrong:

1. The router's logits from another kernel than the 16-bit one-row matvec
   (the prefill's tensor matmul the batch took past eight rows, which 9 to 16
   rows would catch).
2. A selection that is not the one-row selection kernel on the row's logits.
3. The shared expert's gate, up and SwiGLU from another kernel or simdgroup
   count than the one-row step's (the batch's
   `ds4_gpu_shared_gate_up_swiglu_q8_0_rows_scalar_tensor` to eight rows and
   the prefill's rows form past them).
4. The routed experts from the batch kernels (the multi-token gate, up, SwiGLU,
   down and sum) instead of the one-row path with the rows on the grid.
5. A row past the batch written.
6. The arm testing another path than the run asks for: before the cases it
   asks the core's generic rows form to take two rows and asks the batch
   whether decode's concurrent shared expert is on
   (`glm53_shared_mid_concurrent`), and fails unless both answer as the run's
   switches mean.

The old kernels' differences are printed without failing.

The target runs the binary five times. The default run takes the generic
routed rows form and decode's concurrent shared expert. Under
`DS4_METAL_Q2_SLOT_SUM=0` the routed experts lose the Q2_K slot sum, so the
rows form refuses more than one row and the batch runs each row's routed
experts on the one-row call (`glm53_routed_moe_session_row_at_a_time`), held
to decode under the same switch, whose concurrent FFN still takes the experts.
Under `DS4_METAL_DISABLE_GLM_PARALLEL_FFN=1` decode runs the shared expert
serially and the batch runs it a row at a time on decode's serial call (the
per-row branch of `glm53_shared_mid_session_rows`), held the same way. Under
`DS4_METAL_DISABLE_ROUTED_PAIR_SWIGLU_FUSION=1`, and with `--quality` (the
binary sets the core's quality mode, `ds4_gpu_set_quality`, and the graphs'
`quality`), the routed experts cannot take a fused route: decode's one-row FFN
must then start no concurrent FFN, run the shared expert serially and the
routed experts unfused, and succeed (before, it started the concurrent FFN,
the routed call refused it and the step failed), and the batch must run both a
row at a time on those calls and equal it. The Q4_K arm runs in the first four
runs and is untouched by those switches; the `--quality` run holds the Q2 arm
only.

### `test_glm_batch_rows.c` (`make test-glm-batch-rows`)

With `--mtp MODEL`, the binary instead exercises a GLM-5.3 Flash compact
graph and its internal MTP predictor at 4K context. Groups of 16 and 9
include cold and primed predictors, a partial rejection, full acceptance
and a one-row budget. It frees the group before independent scalar replay
checks the checkpoints, logits, next draft IDs and committed predictor KV.
Run this existing model-backed mode with `make test-glm53-batch-rows-mtp
DS4_TEST_MODEL=/absolute/model.gguf`, through the queue's `studio-test`
workflow. The target fails when the file is absent. The ordinary
`test-glm-batch-rows` target remains model-free.

GLM-5.3 Flash's session batch over its DSA attention
(`glm53_attention_session_rows` in `models/glm53/ds4_glm53.c`): the query
low-rank product over every row (`kernel_core_head_rowdot_rows`), each
session's attention core to its latent sum (`kernel_glm_attention_indexed_decode_lora`
or the split's `_reduce_lora`/`_reduce16_lora`) and the value projection over
every row (`kernel_glm_attention_value_rows`), against each session alone on
the one-row step's calls (the query product, then the split attention from 513
visible rows and the unsplit one below). No model; random weights in the file's
types. The ways it can be wrong, each checked word for word on 2, 3, 4, 8, 9, 12
and 16 sessions, every output and both arms' latent scratch poisoned with NaN
first (the alone arm and the batch each hold their own partial sums, so a split
the batch did not fill reads poison):

1. A row reading another row's query or writing another's output (the row
   strides of the query rows kernel and of the value rows kernel).
2. A row taking another kernel than its one-row step: sessions at 2, 300, 512,
   513, 1,024, 1,025, 2,048 (the split's fixed sixteen-block reduce) and 2,050
   visible rows side by side, so unsplit and split rows, both block sizes, share
   one batch.
3. A latent sum that is not the one the kernel held, or a projection that is
   not the row's kernel's: the heads compared bit for bit, with `attn_v_b` in
   Q8_0 (the file's, one thread an output in both kernels) and in Q4_K (where the
   split's reduce projects a simdgroup an output and the unsplit kernel over an
   f16 cache a thread an output).
4. A write past the batch: the rows after the last session must keep the poison.
5. A verify block taking the batch's query rows: the verify's call
   (`ds4_gpu_glm_qk_lowrank_rows_typed_tensor`) must still refuse GLM-5.3
   Flash's 256-wide query, as it did before the batch's rows form; only the
   batch's own entry (`ds4_gpu_glm_qk_lowrank_session_rows_typed_tensor`)
   takes it.

Then the time of one layer's attention for 2, 4 and 8 sessions at 400 and
1,500 visible rows: a row at a time on the batch's old kernels, a row at a time
on each session's one-row kernels, and the rows form.

The fused projections a session batch and a verify block take, at the file's
shapes: KDA's q, k and v (4096 to 8192 each) and DSA's q_a and kv_a (4096 to
1536 and 512) in one dispatch over every row
(`ds4_gpu_matmul_q8_0_multi_rows_tensor`, `kernel_mul_mv_q8_0_f32_multi3_rows`),
against decode's one-row fused matvec (`ds4_gpu_matmul_q8_0_multi_decode_tensor`)
on each row, word for word on 1 to 8, 9, 12 and 16 rows, outputs poisoned first
and the rows past the call kept poisoned. A session batch of 2 to 8 rows takes
these five on the plain rows matvecs instead (`glm53_graph_matmul_rows`: one
threadgroup reads an output pair's weights once for every row), so each case of
1 to 8 rows also holds those to the same one-row fused matvec, word for word, at
the counts `ds4_gpu_matmul_q8_0_rows_read_weights_once` answers for, and prints
the count of differing words at one row. Then the time of the three at the same counts:
the plain rows matvecs, each row's one-row fused matvec and the one rows
dispatch.

The BF16 rows forms a session batch takes where one-row decode runs the core's
BF16 matvec (`core/core_bf16.metal`): `kernel_core_mul_mv_bf16_f32_splitk_rows`,
`_wide_rows` and `_row_rows` (`ds4_gpu_core_matmul_bf16_decode_rows_tensor`)
against `ds4_gpu_core_matmul_bf16` on one row, `_splitk_multi3_rows` and
`_wide_multi3_rows` (`ds4_gpu_core_matmul_bf16_multi_rows_tensor`) against
`ds4_gpu_core_matmul_bf16_multi_decode_tensor`, and `_qkv_rows`
(`ds4_gpu_core_matmul_bf16_qkv_rows`) against `ds4_gpu_core_matmul_bf16_qkv`, at
GLM-5.3 Flash's shapes: the indexer key and gate, KDA's f_a, g_a, beta, f_b and
g_b, KDA's q, k, v and output, and the output head. Each rows kernel calls its
one-row kernel's body with the row from the grid, so the bits are the one row's
by construction; the ways that can still go wrong, each checked word for word at
1 to 8 rows, inputs random and every output poisoned with NaN first:

1. A row reading another row's input or writing another row's output (the row
   stride the rows kernel adds; each matrix of a multi call reads its own input).
2. The rows entry choosing another kernel than the one-row call would for the
   same shape: split-K under 512 outputs, wide above, and the plain row kernel
   when the wide one is off. The indexer key runs again under
   `DS4_METAL_DISABLE_GLM53_BF16_MV_SPLITK=1` (the wide kernel) and under
   `DS4_METAL_DISABLE_GLM53_BF16_MV_WIDE=1` (the row kernel).
3. Another simdgroup count than the one-row dispatch's: eight for split-K and
   wide, the device's count for the row kernel.
4. A matrix of a multi call taking another's arguments: three matrices of
   different widths (f_a and g_a 128 outputs, beta one a KDA head).
5. A write past the rows: the rows after the last keep the poison.
6. The q/k/v form runs only on the M3 Ultra, as its one-row form does; on
   another GPU both refuse and the test says so.

The q/kv norms and cache store over a verify block's rows (one session,
consecutive positions starting at 100, 2,047, 4,093 and 32,766): one call of
`ds4_gpu_glm_qkv_norm_store_compact_kv_tensor` for 1, 2, 3, 4 and 8 rows
against one call a row, the q rows and the whole cache compared word for word
after both were poisoned. It prints how many words of the plain rows norm
(`ds4_gpu_rms_norm_weight_rows_tensor`), which a verify block's q_b read
before, differ from the fused kernel's q, and times the old plain norm then the
store, one call a row, and one call for the rows.

The session batch's own-state stages, each against the one-row call on each
session, word for word, 1 to 8, 9, 12 and 16 sessions (up to
`DS4_GPU_BIND_ROWS_MAX`, the most a rows form takes): the q/kv norms and cache
store (sessions at unrelated positions from 7 to 4,100, the q rows and each
session's latent and rope caches compared after all were poisoned) and the KDA
recurrence (each session's conv and recurrent state starting from the same
random state as its alone copy, the output and both states compared). Where a
stage runs on its tape (`glm53_rows_taped` over `glm53_dsa_norm_store_row` or
`glm53_kda_recurrence_row`), a tape that did not replay when tapes are on at 2
to 8 rows, or replayed when they are off or past the eight rows a tape set holds
(`DS4_ROWS_TAPED_MAX`; more run a row at a time), fails: what `glm53_rows_taped`
returns is the evidence.

Sessions at any position: 1 to 8, 9, 12 and 16 sessions at positions from 1 to
65,539 side by side (below 2,051, at 513 and up to 1,024 visible rows where the
split takes blocks of 32, at exactly 2,048 where it takes the sixteen-block
reduce, at the boundary 2,050/2,051, and at 4K, 32K and 64K, every remainder of
the pool of four), each running DSA's indexer path
from its rows' inputs: the indexer key and gate projections and the session's
pooled key update (`ds4_gpu_glm53_indexer_pool_update_tensor`), then its
selection (the fill below 2,051 positions, past them its own indexer query,
weights, scores, top-k and pool expansion, `glm_graph_indexer_select_one`) and
its attention core chosen by its own selected count. The batch arm runs the
batch's code (the key and gate projections on the rows form of decode's BF16
multi-matvec, `glm53_indexer_kg_session_rows`, then each session's pooled-key
update and selection through the batch's tape, `glm53_rows_taped` over
`glm53_dsa_select_row` on sessions holding the per-session graphs and a batch
graph holding the key and gate rows, the q rank norm and the attention norm,
then `glm53_attention_session_rows`); the alone arm
runs the one-row step's calls in its order (the key and gate in decode's one
multi-matvec), on separate per-session scratch and
caches reset from the same state. Compared word for word: each session's pooled
keys and pool tails, its selected rows, its qk_low and its heads; every
scratch buffer and output is poisoned with NaN first and the rows past the batch
must keep the poison. The selection's tape must have replayed at 2 to 8 rows
when tapes are on and must not have when they are off or past eight rows. Then the time of
one layer's attention with its indexer for 2, 4 and 8 sessions at 4,097,
32,771 and 65,539 positions: taking turns on each session's one-row step
against the batch.

Its second run, under `DS4_METAL_DISABLE_GLM_BATCH_ROWS=1`, checks that the
graph, the switch's one reader, turns the batch's rows off, that a verify
block's query product still refuses the 256-wide query, and that sessions past
2,051 positions take turns; its third, under
`DS4_METAL_DISABLE_GLM_BATCH_INDEXED=1`, that sessions at 2,051 positions and
past take turns again. Its fourth, under `DS4_METAL_DISABLE_GLM_BATCH_TAPES=1`, runs
the whole first check again with the batch's own-state stages (the pooled-key
update and selection, the norms and store, the KDA recurrence, the attention
core) a row at a time instead of recorded and replayed side by side, and checks
the switch turns the tapes off: the selection, norm-store and KDA stages must
report running a row at a time. The DSA indexer's query and weight projections
and the KDA, norm-store, pool and core stages run as rows only under
`DS4_METAL_GLM_ROWS_<STAGE>=1` (INDEXER_Q, KDA, STORE, POOL, CORE); the four
runs above set all five. Its fifth, without `DS4_METAL_GLM_ROWS_INDEXER_Q=1`,
runs the whole first check with the indexer's projections on each row's tape;
in the runs that set it the sessions check takes them as one
rows dispatch each (`glm53_indexer_q_session_rows`, the core's BF16 decode-rows
form over every row's q rank norm and attention norm) whenever a session is past
2,051 positions, and fails if the projections ran as rows without the switch or
stayed on the tape with it. Its sixth sets none of them: every own-state stage
stays on its tape, as shipped.
Its seventh, without `DS4_METAL_GLM_ROWS_KDA=1`, holds
the KDA recurrence on its tape; in the
runs that set it the KDA check runs it as one dispatch for every session
(`kernel_glm53_kda_decode_sessions`, each row its own session's conv and
recurrent state through the core's row address table) and fails if the rows
form and the switch disagree. Its eighth, without
`DS4_METAL_GLM_ROWS_STORE=1`, holds the q/kv norms and compact store on
their tape; in the runs that set it the norm-store sessions check (sessions at
positions below and past 2,051, every residue mod 4) runs them as one dispatch
for every session (`kernel_glm_qkv_norm_store_compact_kv_sessions`, each row its
own position and caches) and fails if the rows form and the switch disagree.
Its ninth, without `DS4_METAL_GLM_ROWS_POOL=1`, holds the pooled-key
update and the fill of rows below 2,051 positions on the selection tape; in the
runs that set it the positions check runs them as one dispatch each for every session
(`kernel_glm53_indexer_pool_update_sessions`,
`kernel_glm_fill_selected_range_sessions`), leaves only the rows past 2,051
positions on the tape, and fails if the rows form and the switch disagree or
if any other row stayed on the tape.
Its tenth, without `DS4_METAL_GLM_ROWS_CORE=1`, holds the attention core
on its tape; in the runs that set it the type and position checks run it as one
dispatch a kernel its rows take (`ds4_gpu_glm_attention_indexed_decode_lora_sessions`:
the unsplit kernel, the two split partial kernels by whether a row's selection is
taken valid, the generic and sixteen-block reduces), with 2 to 16 sessions at 2 to
2,050 visible rows (unsplit, split by 32 and by 128 rows, the sixteen-block
reduce at 2,048) and selections taken valid and not in one step, and
`glm53_attention_session_rows` counts the rows it ran as rows: the checks fail if
that count and the switch disagree. The core's tape itself returns no evidence
of a replay; both ways hold its bits to the one-row step.

### `test_glm_ffn_rows.c` (`make test-glm-ffn-rows`)

The full GLM-5.3's verify rows against its decode, piece by piece, at the file's
own shapes (6144 in, 256 experts, eight used, a 2048-wide shared expert in
Q8_0). No model. A pipeline's drafted cycle runs a span's rows through the
batched FFN and decode runs one row. On 2026-10-27 the two parted at the first
routed-expert layer of the first generated position, while the routed experts
themselves matched (`test_metal_moe_prefill --glm-decode`) and decode's one-row
FFN run per verify row matched decode at every layer. So each other batched
piece is held to the one-row kernel decode calls, rows 2 to 8, bit for bit,
every output poisoned first:

1. the router's logits: `ds4_gpu_matmul_f32_rows_exact_tensor` against
   `ds4_gpu_matmul_f32_tensor` one row at a time;
2. the router's choice: `ds4_gpu_router_sigmoid_select_batch_tensor` against
   `ds4_gpu_router_sigmoid_select_tensor` (ids, weights, probabilities);
3. the shared expert's gate, up and mid:
   `ds4_gpu_shared_gate_up_swiglu_q8_0_rows_scalar_tensor` against
   `ds4_gpu_shared_gate_up_swiglu_q8_0_tensor`;
4. the shared expert's down: `ds4_gpu_matmul_quant_rows_scalar_tensor` against
   `ds4_gpu_matmul_quant_tensor` with one row;
5. the shared expert's mid as decode makes it:
   `ds4_gpu_shared_mid_swiglu_q8_0_tensor` (`glm_graph_encode_shared_swiglu_one`),
   a kernel of its own, against the rows' mid.

### `test_glm53_kda.c` (`make test-glm53-kda`)

Among its KDA checks: the prefill output kernel that also writes the half rows
the KDA output projection reads (`kernel_glm53_kda_prefill_output_half`),
against the kernel without them on the same 17 tokens and two heads. The
floats must be the old kernel's bit for bit and every half `(half)` of its
float; the halves are poisoned first and a sentinel past the last must
survive.

It also holds GLM-5.3's rollback swap (the default; `DS4_GLM53_ROLLBACK_SWAP=0`
backs up instead, SPECULATIVE_DECODING.md): for 2 to 8 rows and every kept count
from 0 to the rows, three blocks a case, the state the swap leaves
(`ds4_gpu_glm53_kda_window`, then `ds4_gpu_glm53_kda_window_keep` on a partial
keep, then the slot flip) against the backup, stash and re-run and against the
kept rows' one-row decode steps. It runs at 64 heads with two sessions, each
its own slots, stash and kept rows, taking turns block by block on one set of
row, output and scratch buffers (batched sessions' shared workspace) and the
second keeping a different count, and at a tensor rank's slices of the heads
with their weights' offsets (32 heads from 32, 22 from 0, 21 from 22, 21 from
43). The ways it can be wrong, each checked:

1. The block writes the entry slot it must leave alone: a keep of none compares
   the slot to the restored backup.
2. A word of the spare slot left unwritten (a head, channel or value row the
   grid misses): the spares are poisoned before each block, and the state is
   compared word for word.
3. A row's arithmetic parting from the walk's (`kernel_glm53_kda_prefill_prepare`,
   `_recurrence`): the convolution window and the recurrent state against the
   re-run, the block's outputs, float and half, against the backup path's,
   each poisoned differently first.
4. The kept raw rows wrong (a section's offset, the row stride, beta): the
   keep's re-run from them against the re-run from the stash.
5. A write past a buffer: guards around the spares, the kept rows, the outputs
   and the keep's scratch, past the slice's own bytes.
6. The slots alternating wrongly across blocks: three blocks a case, each from
   the slot the last one left.
7. A slice reading the wrong heads' weights or state: the slices against the
   walk and decode at the same head offset.
8. One session's block leaking into another's state through the shared
   buffers: the two sessions' states each against their own references.

`GLM53_ROLLBACK_TIME=1` adds a timing line for each row count and kept count
from 1: a block and its put-back over 34 layers, the backup against the swap,
beside the block alone.

### `test_glm_indexer_nax.c` (`make test-glm-indexer-nax`)

GLM-5.3's indexer scores for a prefill chunk on the tensor units
(`kernel_core_indexer_scores_nax`), against an fp64 reference; and a verify
block's few rows (`kernel_core_indexer_scores_rows_direct`), against one-row
decode's kernel bit for bit.

`score[t][row] = sum over 32 heads of relu(q[t][h] . k[row] * scale) * w[t][h]`
for the pooled rows a token can see (`(pos0 + t + 1) / pool`), -inf past them.
The kernel takes 64 tokens x 64 rows a threadgroup, stages the rows' keys once
as half, reads each head's queries as half, and adds the relu terms in
registers; calls of more than 32 rows take it.

The ways it can be wrong, each checked:

1. A token's or a row's score computed from the wrong query, key or head weight
   (a fragment coordinate, a stride): every visible score against fp64 over the
   same half-rounded queries and keys, within 2^-10 of the sum of the terms'
   magnitudes.
2. The relu applied to the sum rather than per head: weights of both signs and
   scores of both signs, so the two orders disagree.
3. Visibility wrong: rows past `(pos0 + t + 1) / pool` must be -inf, and the
   ones before them finite, at a pos0 inside a pool group.
4. Ragged edges: token and row counts that are not multiples of 64 (40, 300,
   4,113 tokens; 620, 1,090 and 1,041 rows); every output is first poisoned with
   NaN, so one nobody wrote fails (1) or (3).
5. Writes past the scores: a sentinel after them must survive.

A verify block of fewer than 8 rows (the MTP chain's 2-3, DFlash's) scores each
row as one-row decode does (`kernel_core_indexer_score_one_direct`), so a
drafted token sees the selection a plain step would. Its ways to be wrong:

6. A score whose bits differ from one-row decode's for the same token (the
   heads added out of order, a product fused into the sum, a wrong query or
   weight stride): every visible score of every token is compared bit for bit
   with `kernel_core_indexer_score_one_direct` run on that token alone over its
   visible rows.
7. Visibility: rows past `(pos0 + t + 1) / pool` must be -inf, at a pos0 inside
   a pool group and at one that ends a group.
8. A row nobody wrote (a row count not a multiple of the four rows a
   threadgroup takes: 1, 2, 3, 5 and 7 tokens over 2,047 and 8,190 rows, the f16
   cache): every output poisoned with NaN first; a sentinel after the scores
   must survive.

A prefill chunk's tiles whose rows are past every token's visible rows are
written -inf without scoring (`kernel_core_indexer_scores_nax_skip`,
`DS4_METAL_DISABLE_INDEXER_SCORES_SKIP=1` scores them). Its way to be wrong:

9. A score that differs from the full scorer's: chunks of 4,096 tokens at
   positions 0, 4,096, 28,672 and 61,440 (contexts to 64K), the 3,300-token tail
   of a 32K prompt, 100 and 33 tokens, against the same call with the skip off,
   every score and the sentinel after them bit for bit, both poisoned first.

### `test_glm_moe_nax.c` (`make test-glm-moe-nax`)

GLM routed experts at prefill on the tensor-unit (NAX) expert GEMMs.
`ds4_gpu_core_moe_pair_batch_tensor` computes, for every token,
`sum_k w[t,k] * down_k(silu(min(gate_k x, c)) * clamp(up_k x, -c, c))`. On M5
the prefill batch can run it on the expert-grouped NAX GEMMs: per-expert token
lists, a gate/up tile that applies the clamped SwiGLU, a down tile, and a reduce
that applies the routing weights. This checks that path against the simdgroup
path it replaces (`DS4_METAL_DISABLE_GLM_MOE_NAX=1`), on synthetic Q4_K experts
at GLM-5.3 Flash's shapes.

The ways it can be wrong, each checked:

1. The clamp not applied, or applied to the wrong operand: run with a clamp
   small enough to bite on most values, where an unclamped or misclamped result
   differs from the reference by far more than rounding.
2. The routing weights lost, doubled, or taken from the wrong slot: every
   token's weights differ, so a slot mix-up moves its output.
3. A token routed to an expert dropped or counted twice, or an expert with no
   tokens writing garbage: token counts that do not fill a tile (300), and
   routes that leave most experts empty.
4. The NAX path never running, so the comparison compares the old path with
   itself: the two round differently, so some bit must differ.
5. Plain wrong arithmetic: each output against the reference within the
   half-precision operand rounding both paths share, relative to the token's
   output magnitude.

`--bench` times both paths at 512, 2048 and 4096 tokens.

### `test_glm_qk_lowrank_nax.c` (`make test-glm-qk-lowrank-nax`)

GLM's batch query low-rank projection on the M5 tensor units. For every token
and head, `qk_low[t][h][j] = sum_k W[h][j][k] * q[t][h][k]`, k over the head's
qk_nope query dims, W a Q8_0 matrix of 512 rows per head. At prefill that is one
small GEMM per head, which the simdgroup kernel runs as dot products. The tensor
version runs the heads as the batch of the NAX Q8_0 matmul, writing straight
into the `[token][head][512]` layout through an output stride; a token count past
the last whole 32-token tile is finished by the simdgroup kernel.

The ways it can be wrong, each checked against the simdgroup kernel
(`DS4_METAL_DISABLE_GLM_QK_LOWRANK_NAX=1`):

1. A head's output written into another head's slot, or a token's into another
   token's: the output stride and batch offset; every element is compared.
2. The query's rope tail read as part of the nope dims, or the token stride
   taken as qk_nope instead of the whole row: qk_dim 256 against qk_nope 192.
3. The tokens past the last whole tile lost or computed twice: 300 tokens (9
   whole tiles and 12 more), and 17 (no whole tile at all).
4. The other matmuls through the same kernel disturbed by the output stride:
   they leave it zero and must read exactly as before, which the Q8_0 and expert
   tests pin.
5. The tensor path never running: some bit must differ from the simdgroup
   kernel on a tile-aligned count.

Tolerance: within 1e-3 of the row's largest magnitude, the half rounding of the
dequantized weights in the tensor tile.

It also checks a verify block's query low-rank product in one dispatch of the
simdgroup kernel (`ds4_gpu_glm_qk_lowrank_rows_typed_tensor`, a row on the
grid's z) against the one-row call on each row -- decode's kernel -- bit for bit
at every row count a verify block takes (1-8). The ways it can be wrong: a row
reading another row's q or writing another row's output (the strides); a row
left unwritten (the output poisoned first); a threadgroup's work not the one-row
dispatch's. The batched kernel, a different one, differed from the one-row call
at every count when measured on 2026-10-27, so the verify rows do not take it.

### `test_hc_project_rows.c` (`make test-hc-project-rows`)

HC pre's projection of prefill rows with the plain RMS norm folded in
(`ds4_gpu_hc_rms_project_rows_tensor`, `kernel_hc_project_rows_part_*` and
`kernel_hc_project_rows_finish`): `out = (x . fn) / rms(x)` for the 24-wide fn
of GLM-5.3 (BF16) and DeepSeek V4 / V4.1 (F16), against an fp64 reference.

The ways it can be wrong, each checked:

1. An output computed from the wrong rows, weights or K slice (an index or
   stride error in staging x or the fn, or a slice offset): every output of the
   checked rows against fp64, at the row counts prefill runs (32-33 at the first
   block, a 901-row tail chunk, 968 and 3,400-row chunks a 9.5K prompt leaves,
   2,048 / 2,500 / 4,096-row chunks) and every slice count the host picks (32
   at 32 rows down to 1 at 15,360), at each HC width the families have (16384,
   20480, 28672) and both weight types.
2. A row's sum of squares taken from other rows (the half-simdgroup shuffle):
   rows differ in magnitude by up to 2^12, so a borrowed scale is far outside
   the bar.
3. Rows past `n_rows` written (the last block is partial): a sentinel after the
   output must survive.
4. Rows left unwritten: the output is filled with a NaN poison first.
5. A slice left from an earlier call read back: calls alternate in size and
   slice count, each on fresh inputs, so a stale slice fails 1.
6. Bits that depend on more than the shape (the pair's ranks run this on their
   own copies, and `--debug-hash` compares them): two calls give the same bits.
7. A shape it does not take accepted (`out_dim` other than 24, fewer than 32
   rows, a width off 64), or anything accepted with `DS4_HC_PROJECT_ROWS=0`: it
   must return 0 so the caller runs the norm and the matmul.

The switch is read once a process, so `make test-hc-project-rows` runs the
program as the engine ships (checks 1-7) and with `DS4_HC_PROJECT_ROWS=0` (7:
every call refused).

### `test_hy4_chat.c` (`make test-hy4-chat`)

HY4-Flash on `DS4_HY4_MODEL`: the chat template's first and last ids, the
no-think tail and the assistant history's think pair, then twelve greedy
decode steps answering "The capital of France is", which must name Paris,
then three session snapshots saved, reloaded and decoded eight more steps
against the session that never stopped: a text prompt of about 3,300 rows
whose last `HY4_N_SWA` cross the end of the window ring; a prompt with a
synthetic 20-row image span given to `ds4_session_sync_multimodal` (no vision
model), whose length leaves a pool of `HY4_POOL_RATIO` open; and a text turn
whose length leaves a pool open, saved, then extended by both sessions with a
turn carrying the image.

Before greedy decoding, the fixed frontier check verifies the 29 no-think
prompt IDs for "The capital of France is". One session prefills those IDs
and evaluates ten fixed continuation IDs, including both EOS tokens; a
separate session prefills all 39. All frozen IDs must be in the model's
vocabulary. Both sessions must return a full finite logit vector. The test
checks each session's argmax against its copied vector, favoring the lowest
ID on ties, and requires both winners to agree. It prints both IDs and the
full-vocabulary maximum absolute logit gap without bounding it.

`DS4_HY4_MODEL` supplies a path, not a verified weight identity. For the
registered AngelSlim Q4_K_M release fixture, which has 120,832 logits,
compare both emitted IDs with the archived `1dd3cc0` control (`120025` on
each path) after verifying the weights. A generic test pass does not
establish that reference result; even zero gap does not rule out both
paths choosing the same wrong ID. The control's gap of
`0.013079166412353516` is a measurement, not a tolerance.

Comparisons that are exact by design are held at tolerance 0: a second
session prefilled and decoded with the same tokens, and each reloaded session
against the unbroken one after the load and after every step, must give the
same logits bit for bit, since they run the same kernels. From the second
decode step on, a fresh session prefilling every token so far must give finite
logits and the same argmax. Prefill runs the multi-row kernels and decode the
one-row kernels, so those logits differ by rounding: the test prints each
step's `max_abs` and the largest, and fails above `DS4_TEST_LOGIT_TOLERANCE`
only when the recipe sets it. The recipe sets it empty until a measured run
gives the value.

### `hy4_graph_bytes.c --positions` (`make test-hy4-positions`)

HY4's position bookkeeping on the CPU, without a model: text-only chunks and
one-row decode steps must leave `open_pos3` at the start of the pool still
open, as an image chunk would record it, so a later image turn ropes that
pool's key at its own position and not at (0,0,0). The restore-against-
continuous case in `test_hy4_chat` cannot see this alone, since both sessions
carry the same `open_pos3` through the snapshot.

### `test_hy4_tp_schedule.c` (`make test-hy4-tp-schedule`, `make test-session-state`)

Where HY4-Flash's tensor world fires its gates, without a GPU, a model or a
peer. It compiles `models/hy4/ds4_hy4.c` with the GPU code on and links only
stubs of the GPU and engine calls the feed-forward reaches (`-dead_strip`
drops the rest); the stubs record each gate encode, the inputs of the expert
pairs, the router's outputs and the up projection. The ways it can be wrong,
each checked at 1, 4 (batch slot) and 64 (big gate) rows:

1. The per-layer gates of each arm against the design: experts on the
   workers fire SELECT on layers 0-40 and the FFN sum on 1-41 (82 a token),
   the head cut ATTN on every layer and the sum on 1-41 (83), the whole graph
   the sum alone (41).
2. Rank 0 with workers as expert servers: `hy4_layer_ffn_body` fires nothing
   on the dense layer and, on each of layers 1-41, the select at (il-1,
   SELECT) with the send role before the FFN sum, with the big gate's shape
   (`SELECT` and the select buffer, `REDUCE | I64` and the bounce buffer) and
   size; the experts read exactly what `latent_down` and the router wrote, at
   the slot's offsets, and the ids, weights and latent leave the select
   footer clear.
3. Rank 0 with `DS4_HY4_TP_ATTN_SPLIT`: the feed-forward fires only the FFN
   sum and the experts read its own router.
4. A worker: the graph has no residual, latent or KV; `hy4_forward_experts`
   fires the select with the receive role then the sum on each MoE layer, the
   experts read rank 0's region of the slot, and there is no up projection or
   f32 conversion. A `DS4_HY4_TP_ATTN_SPLIT` worker holds the whole graph and
   its KV, and no select buffers.
5. The residual hash covers the last layer's selected ids, weights and
   latent and its int64 sum, on rank 0 from its own slot and on a worker from
   rank 0's.
6. A worker's admission figure (`hy4_family_slice_context`) equals the bytes
   its graph allocates, at 2 ranks and 256K and at 3 ranks and 4K.
7. After the world is lost (`tp.active` off) a new session binds no world.

### `test_hy4_batch.c` (`make test-hy4-batch`)

HY4-Flash's session batch (`hy4_family_batch_encode`, `models/hy4/ds4_hy4.c`)
against each session decoded alone (`hy4_forward`). No model: weights drawn at
random at HY4-Flash's shapes (layers 0, 1 and 2 made, the rest of the 42-layer
trunk sharing theirs; layer 1 carries an Engram table read from an unlinked file
under `TMPDIR`; the head is BF16), caches seeded the same for both, scratch and
logits poisoned first, everything compared byte for byte. `--cpu` runs check 1
only.

1. Engram ids built at a session's own batch row against the session alone.
2. Every row count from 1 to 9 at a 2048-token context: the family's
   `batch.session_ok`, `batch.encode`, `batch.read_logits` and
   `batch.committed`, against each session alone: the logits, every layer's
   latent and rope cache rows, key pools and carries, the position and the
   Engram history. Nine rows run the head as a chunk of eight and a chunk of one.
3. Nine rows again with `DS4_METAL_DISABLE_F32_MV_TOK=1`: every F32 projection
   takes the core dispatcher's one-row fallback.
4. 129 sessions at a 128-token context: encode runs two groups with a commit
   between them, and the workspace made for 2048 is made again.
5. At nine rows, two mirrored ranks (`ds4_gpu_tp_init`): each session's int64
   expert partial on a rank equals the session alone on that rank, and the ranks
   sum to one machine's.
6. The engine's shared workspace outlives every session, is lent to the next
   one, and its free (`ds4_engine_session_workspace_free`, which engine close
   calls) releases its bytes.
7. A full eight-row head chunk stages exact logits. Three sessions decode
   again in a different order after saving and restoring one, then the
   restored session decodes alone. Expert-only workers keep logits missing.

### `test_hy4_dfly2_gguf.c` (`make test-hy4-dfly2-gguf`)

HY4-Flash's DFly2 drafter file (`recipes/hy4-dfly2/`) against what the engine
binds, from the two files' headers alone (`model_header.h`; no GPU, no tensor
data). `DS4_HY4_MODEL` names the HY4-Flash GGUF and `DS4_HY4_DFLY2` the drafter.

1. The drafter does not bind: `hy4_drafter_bind`, the engine's own binder, is
   run on the file and every metadata key, tensor type and shape it checks must
   pass (a `dfly2` architecture, five layers on sparse target layers, block,
   mask token, slot-0 fusion, hidden correction, causal block).
2. A tensor the file carries that the engine silently drops: every tensor must
   be bound, except the confidence head, which the engine does not read; the
   counts must add up.
3. A tensor bound twice.
4. A draft layer's attention shaped unlike the target layer whose KV it shares
   (`q_a`, `q_b`, `kv_a`, `k_b`, `v_b`, sinks, gate, output).

### `test_hy4_dfly2.c` (`make test-hy4-dfly2`, on the Studio)

One engine opened with `--dflash --mtp-model` runs each case twice: a session
of one-row decode (`ds4_session_eval`) and a session through
`ds4_session_eval_speculative_argmax`, 256 tokens each at context 16384, and
every token must be the same; the drafter must have drafted (a run that never
drafts proves nothing). The cases are a short prompt, prompts that end just
below positions 2048 and 4096 so the generation crosses the indexer's top-k
width changes, and an image prompt for the M-RoPE rewind. Arguments:
`DS4_HY4_MODEL`, `DS4_HY4_DFLY2`, `DS4_HY4_MMPROJ`, `DS4_HY4_IMAGE`.

### `test_joyai_tokenizer.c` (`make test-joyai-tokenizer`)

HY4's tokenizer pieces, without a model: the exact pre-tokenizer split
(joyai-llm, deepseek-v3 and hy_v4 share one regex) and the rendered-chat match
of a family's special tokens by their own text.

1. The split: `bpe_tokenize_text_joyai`'s piece lengths against
   `tests/joyai_pretokenizer_cases.txt` (made by
   `gguf-tools/gen_joyai_pretokenizer_cases.py` from the `pre_tokenizer` in
   tencent/Hy4-flash `tokenizer.json`). `DS4_JOYAI_CASES` names another file.
2. The arm: on inputs the exact split cuts differently from the DeepSeek V4
   one, V4.1 keeps the DeepSeek V4 split by default and `DS4_JOYAI_EXACT_SPLIT=1`
   gives it the exact one (`.chat.joyai_split_arm` in the V4 and V4.1 tables).
   The KV namespace's split tag follows it: V4.1's table names nothing with the
   switch unset and `joyai` with it set, and HY4's table always names `joyai`.
3. Own-text specials: on a vocabulary carrying four HY4 markers in its extra
   special-token list, the rendered-chat tokenizer gives each marker text its
   one id and tiles the text, while near misses (`<think>`, a marker with a
   wrong closing byte) stay text. One marker, `<think:6124c78e>>`, extends
   `<think:6124c78e>`, so where both match the longest match must win.

### `test_layer_pack.c` (`make test`)

Tests the monotonic-contiguous layer placement packer. Pure C99: no CUDA, no
Metal. It builds and runs on any host.

### `test_metal_command_memory.c` (`make test-metal-command-memory`)

Exercises the C entry points without an Objective-C caller's autorelease pool.
The make target runs it under `MTL_DEBUG_LAYER=1`, once with no argument and
once each with `row`, `session`, `batch` and `big`.

### `test_metal_session_batch.c` (`make test-metal-session-batch`)

A model-backed correctness oracle for native Metal session batching. It is
skipped when the model is missing. Run it with:

```
DS4_TEST_MODEL=MODEL.gguf make test-metal-session-batch
```

`make test-metal-session-batch-dsv41` runs the isolation check with
`DS4_TEST_SESSION_COUNT=8`, `DS4_TEST_CONTEXT_SIZE=32768`,
`DS4_TEST_BATCH_ISOLATION=1` and the first session reading
`tests/ring_wrap_story_prompt.txt`, so the batch storage a context of 32,768
rows needs and the carry rows a prompt past one chunk fills are the ones eight
sessions share; it is the target a V4.1 change owes.

Optional steering coverage:

```
DS4_TEST_DIRECTIONAL_STEERING_FILE=DIRECTION.f32
DS4_TEST_DIRECTIONAL_STEERING_FFN=1
DS4_TEST_DIRECTIONAL_STEERING_ATTN=0.25
```

### `test_metal_tp_cancel.c` (`make tests/test_metal_tp_cancel`)

No target runs it. It runs on two dedicated Metal hosts, and the peer is the
ordinary `ds4` worker.

### `test_metal_tp_spec.c` (`make tests/test_metal_tp_spec`)

No target runs it. A physical two-rank DSpark oracle; the peer runs the
ordinary `./ds4` worker. It checks the committed tokens against the serial
target's logits, then appends to the live speculative cache and repeats,
across compression boundaries.

### `test_multi_machine.c` (`make test-multi-machine`, part of `make test`)

It simulates several machines and exercises both tensor
parallelism and pipeline parallelism as if each ran on its own machine.

The tensor part simulates a leader and (world - 1) workers in-process over
socketpairs, with the real `ds4_tp` transport. It checks:

- world adoption: a worker with no world set adopts the leader's resolved
  world in the hello;
- the vocabulary-split output head with the last rank's remainder (world 4,
  vocabulary 14: slices of 3, the last 5);
- the transport's aggregate reporting.

The pipeline part drives the real coordinator route planner
(`dist_route_search_workers`, through its `DS4_TEST_HOOKS` wrapper) over
synthetic worker layer ranges. It checks that N workers chain into a complete
route for an even split and for an uneven, overlapping split, that a split
missing coverage is rejected, and the case of a final worker without an
output head.

It also checks the pipeline's image span table (`DS4_DIST_WORK_F_IMAGES`), on
WORK frames that carry hidden rows and a two-stage route as real ones do:

- a frame without images is the bytes it was before, and with images only the
  flag word and the table at the end differ;
- the table splits off at its offset and gives back token start, token count,
  layout and grid with no rows; a table out of the context, truncated or
  overlapping is refused, as is a grid dimension larger than the image's token count;
- the coordinator sends spans only for a family with `stage.image_spans`;
- the real worker (`dist_worker_process_work_payload`) refuses a table for a
  family without it and on a stage from layer 0; on HY4-Flash's own family ops
  it binds the frame's spans (token start, token count, layout, grid, no rows)
  for the eval through `session.sync_images`, binds nothing for a plain frame,
  and leaves none bound after it;
- a stage passing the chunk on (`dist_forward_work_to_next`) keeps the table.

The worker runs on a dummy engine whose eval fails at "requested layer slice
... is not loaded", the proof it got there. That a stage hands its own spans to
the forward after a successful eval needs a stage that evaluates, and is left
to the pipeline arms.

It checks the stage KV payload layout of a family with `stage.payload_shape`,
on synthetic slice files under a toy shape with a 40-byte state block
(`dist_stage_write_layers` and `dist_stage_split_layers`):

- slices from one, two and three stages join into the single-machine stream,
  with the state block taken once from the first stage's slice (the later
  slices' blocks are filled differently, so a block from the wrong stage
  fails);
- that stream split at a moved cut gives each stage its header (tag, rows,
  layer range), a copy of the block and exactly its layers, and joining those
  slices gives the stream back;
- a stream with bytes left after the last slice is refused as trailing bytes;
- a pipeline save taken mid-prefill (`dist_save_parts_settle_logits`) writes
  every logit as the quiet NaN `0x7fc00000` (compared as bits, since fast math
  makes `isnan` unreliable), and one whose logits are known leaves them alone.

It also checks that a coordinator session gets its distributed route from
`ds4_session_create`'s shared step (`ds4_session_create_graph`), not from each
family's `session.create`: an HY4-Flash session whose family create attaches
nothing, on an engine with `--role coordinator --layers 0:20`, holds a route
whose local layers are 0 to 20.

The live pipeline fixture checks token-zero text replay on a replacement
route, including decode after route loss. A new text prompt that shares
the old image's placeholder tokens can start cold after rewind, whether
the rewind reaches zero or retains the old image's token range.
Decode recovery of the retained image transcript still refuses to replay
without the original rows. The coordinator reads image state through the
session implementation because the model-free fixture links a CPU session
allocation into the GPU-built coordinator.

The transport is compiled inline, as `tests/test_tp_commands.c` does; the
planner and the WORK frame paths come from `ds4_distributed_test_hooks.o`
(`ds4_distributed.c` built with `-DDS4_TEST_HOOKS`).

### `test_muse_batch_rows.c` (`make test-muse-batch-rows`)

The model-free production-dispatch case borrows one prefill workspace across
sixteen miniature sessions and compares widths 8, 9 and 16, including a
reordered step, against independent scalar sessions. It compares the entire
vocabulary's logits and serialized cache state for text and precomputed image
embeddings. It does not run an image encoder, DFlash or a full Muse model.

Muse Spark's session rows (`muse_rows_step`, `models/muse/ds4_muse.c`): every
call the batch makes over several sessions' rows at once, and the per-session
stages it records on tapes, against the one-row call for each row in turn. No
model: weights drawn at random with every block's scale finite, at Muse
Spark's shapes (8192 wide, 128 query heads and 16 KV heads of 64, a 4096-wide
latent, 4096-wide experts, eight a token, 202,048 logits), at 1, 2, 3, 4 and 8
rows, every output poisoned with NaN first and compared word for word. The ways
a batched row could differ from the same row alone, each checked:

1. A dense projection on another kernel, NR0 or simdgroup count at R rows: q,
   the attention output, the latent down and up and the head through
   `ds4_gpu_matmul_q6_K_decode_rows_exact_tensor` (Q6_K, the one-row quant
   matvec's simdgroups) and `ds4_gpu_matmul_q8_0_decode_rows_exact_tensor`
   (Q8_0; the head past 65,536 outputs, where both take eight) against
   `ds4_gpu_matmul_quant_tensor` one row at a time.
2. The fused q/k/v/gate join against separate dispatches: the one-row step
   joins them (`ds4_gpu_matmul_join_decode_tensor`), so the batch's q takes
   the join's simdgroup count (`joined`) and k, v and gate the Q8_0 rows form,
   held to the join's outputs a row at a time, q as Q6_K and as Q8_0.
3. A row's scratch at another row's offset, a norm or gate summed over another
   row: the attention, q and k, FFN, pre-expert and output norms, the plain
   embedding norm, the head norm with its gate, the residual with the next norm
   and the last layer's residual, at R rows against one.
4. The expert kernels choosing another grid at R tokens: the router's top
   eight of 256, the expert gate/up and down at R tokens (IQ2_XXS over 256
   experts; Q2_K, Q8_0 and MXFP4 over 16; the core's routed matvec has no
   Q5_K or Q6_K form, so those are not held) and the per-slot-norm
   combine, against one token each. Q4_K's gate/up picks its rows a simdgroup
   by the token count on an M3 Ultra and an M5, so the batch calls it a row at
   a time and the test holds its down only.
5. The narrowed router over R rows on another kernel, NR0 or simdgroup count,
   or a row's input or logits at another row's offset: its rows entry
   (`ds4_gpu_matmul_narrow_rows_exact_tensor`) takes only forms that are the
   one-row kernel over the rows (`kernel_mul_mv_bf16w_f32_4_rows` for a BF16
   copy, the E4M3 grid form, never a `tok` or held form, which sum several rows
   in one threadgroup), held to `ds4_gpu_matmul_narrow_tensor` a row at a time
   at 8192 -> 256 with the copy BF16 and E4M3; where it refuses the batch runs
   the one-row call on each row's view.
6. The softcap over the wrong span: R rows of logits capped in one dispatch
   against each row's own.
7. The embedding of R tokens against each token alone, Q8_0 and Q4_K (the
   published file's).
8. A position or key count taken from another session: each row's rope, K/V
   store, window mask and attention recorded on a tape at its own session's
   position over its own ring and replayed side by side
   (`ds4_gpu_tape_begin_row`, `ds4_gpu_tapes_replay`), against the same calls
   a session at a time: the heads and every session's caches, with rings
   before and after the wrap and key counts off the 32-key block (the KV pad's
   scratch a slot of its own).
9. A write past the rows: the row after the last still poison.
10. A non-finite output from the one-row calls, which would make two equal
    NaNs pass.

This test does not build `models/muse/ds4_muse.c`: how the rows step wires
these calls together (which scratch each reads and writes, the x/x2
alternation, layer 0's norm and the last layer's residual, the head into the
batch logits and each row's copy, a second step of rows on the same scratch,
`committed`) is held by the model oracle, `make test-metal-session-batch`
(`test_metal_session_batch.c`), with `DS4_TEST_MODEL` the Muse Spark file,
which runs the rows by default. It sets `DS4_METAL_SESSION_BATCH_LOG=1` itself.
Three runs:

1. `DS4_TEST_SESSION_COUNT=9 DS4_TEST_LIVE_CONTROLS=1`, the built-in prompts,
   the default 512-token context: nine sessions at different positions decode
   six steps (`DS4_TEST_DECODE_STEPS`) as one batch each, a step of eight rows
   and a step of one on the same owner's scratch, the rows reversed on odd steps
   so the owner changes; then a batch of nine after another session's prompt is
   read (`ds4_sessions_eval_batch_with_prefill`, which for Muse Spark syncs the
   prompt and batches the nine). Every batched step of every session is
   compared with `ds4_session_eval` of the same tokens, live beside the batch
   and again from fresh sessions afterwards, at `DS4_TEST_LOGIT_TOLERANCE`'s
   default of 0: the largest absolute difference of any logit must be 0 (a
   +0/-0 pair passes it), the argmax must agree and a non-finite logit fails.
   The ninth session's prompt is the first's (`prompts[i % 8]`), and with the
   rows reversed the step of one always holds the twin of the first step's
   first row, so a row of the second step read at the first step's offset
   gives the same numbers: this run cannot catch that.
2. The same with `DS4_TEST_PROMPT_FILE` (a prompt past 4,096 tokens and
   under the context: `tests/ring_wrap_story_prompt.txt`, the first 24 KB of
   `long_context_story_prompt.txt`),
   `DS4_TEST_CONTEXT_SIZE=8192` and `DS4_TEST_SKIP_MIXED=1`, without
   `DS4_TEST_LIVE_CONTROLS`: every decode step past position 4,096 writes and
   reads the sliding layers' rings after their wrap (the ring holds
   `2 * DS4_N_SWA` = 4,096 rows), held to one-row decode at tolerance 0. Every
   session reads the file, so the nine rows are equal and this run says nothing
   about one row read at another's offset. Live controls would double the
   sessions alive, more than a 256 GB machine admits at this context beside the
   weights, and the mixed step's eleven sit near that limit (run 1 covers it);
   the comparison from fresh sessions afterwards still covers every step.
3. `DS4_TEST_BATCH_ISOLATION=1 DS4_TEST_SESSION_COUNT=9` with the same prompt
   file and context: the first session reads the long prompt, its eight
   companions the built-in ones, so its wrapped ring sits beside short ones in
   each step. The batch runs twice with other companions and another row order
   (its row moves between the step of eight and the step of one); its logits
   at every step must be the same bits both times (tolerance 0), which a row
   read at another row's offset breaks, across the two steps of rows as well.
   It compares batch with batch, not with one-row decode; runs 1 and 2 do that.

A step that takes turns falls back to `ds4_session_eval` and passes, so a
pass proves the rows only beside the batch log: the job requires no line
`session batch takes turns`, the one-time `Muse Spark's session batch runs`
line, and one `metal session batch rows=9 ... family=muse ...
native_muse_rows=1` line for each batch: seven in run 1, six in run 2, and in
run 3 twelve with `rows=9` and one with `rows=8` (the companions' batch beside
the prompt's sync). A missing model prints `skipped` and exits 0, so it also
requires the `PASS` line.

### `test_muse_kernels.c` (`make test-muse-kernels`)

Muse Spark's Metal kernels against the double-precision reference of
`tests/muse_ref.h`, at the model's shapes and at small ones of the test's own,
with every output buffer poisoned first. The last cases run a whole layer
through the call sequence the family's graph uses (`models/muse/ds4_muse.c`):
one token (the one-row expert kernels) and forty (the expert tiles), over a
linear cache and over a sliding layer's ring. The residual fused with the norm
after it (`ds4_gpu_core_rms_norm_residual_norm_tensor`) is held to the two calls it
replaces bit for bit, its residual and its norm, at 8,192 wide and one to eight
rows with and without the input scale, its guard after the rows poisoned; the
fused arm fails if it did not run (`DS4_GPU_TEST_REQUIRE_RESIDUAL_NORM_FUSED`),
and at one row it prints both arms' times (a batch of twenty calls, the median
of five). Nine and forty rows and a 256-wide row take the two calls. A
decode token's k, v and gate projections as one `kernel_mul_mv_q8_0_f32_multi3`
dispatch (`ds4_gpu_matmul_q8_0_multi_decode_tensor`) are held to the three
one-row calls Muse Spark makes otherwise (`ds4_gpu_matmul_quant_tensor`), every
output float and a poisoned guard, at 8,192 -> 1,024, 1,024 and 8,192, alone and
as a two- and a three-rank cut's rows; alone, both arms are timed. The q
projection joined to them (`ds4_gpu_matmul_join_decode_tensor`,
`kernel_core_mv_join4`) is held the same way to the four one-row calls, with q
as Q6_K and as Q8_0, at 8,192 -> 8,192, 1,024, 1,024 and 8,192, whole and at
every rank's KV heads of every world from two to sixteen ranks (136 cuts a
format); it prints the count of differing floats and, whole, its time a call
against q then the three in one and against four calls, and prints `FAIL` and
exits 1 on a differing float, a guard written or a refused join. The head's
rows by rank (Q6_K, 8,192 -> 202,048, every rank of two to four ranks on 32-row
blocks) are held to the whole head's rows the same way, with a rank's half
timed against the whole. `MUSE_QKVG=1 ./tests/test_muse_kernels` runs those
two checks alone.

`MUSE_ROUTED_BW=1 ./tests/test_muse_kernels` times Muse Spark's decode experts
instead, the routed-bandwidth split ADDING_A_FAMILY.md asks for before an
expert kernel is rewritten: eight slots of a 64-expert pool of 4,096 x 4,096
IQ2_XXS matrices (each expert read again only after eight calls), one row, for
the gate/up and the down kernels: the shipped kernel on fresh experts and on
the same eight every call; three stubs on fresh experts
(`DS4_CORE_MOE_IQ2_PROBE=weights|acts|gathers`, the kernel's grid, lane map and
tables with its products replaced: the weight bytes alone, then the activations
as its lanes read them, then the grid and sign gathers); then a fresh Q8_0
matvec of the same bytes (its copies read in turn through the pool). With
`MUSE_ROUTED_BW_SWEEP=1` it adds every row count a simdgroup (1, 2, 4) and
threadgroup size (128-1,024, `DS4_CORE_MOE_IQ2_THREADS`), each checked bit for
bit against the shipped kernel (2026-11-01: none beat the shipped tiling by more
than 1.2 us on either chip). Each line is a median of seven batches of forty
calls in GB/s of weights.

### `test_muse_tokenizer.c` (`make test-muse-tokenizer`)

Muse Spark's tokenizer and chat rendering, without a model.

With no arguments (as the target runs it): the o200k pre-tokenizer's cuts
against the regex they implement, on `tests/muse_pretokenizer_cases.txt`
(made by `gguf-tools/gen_muse_pretokenizer_cases.py` from the `regex` module).

With a split's first shard, which carries the tokenizer and no tensors:

    test_muse_tokenizer --shard FIRST.gguf --mode text      < text
    test_muse_tokenizer --shard FIRST.gguf --mode rendered  < transcript
    test_muse_tokenizer --shard FIRST.gguf --mode prompt SYSTEM < prompt
    test_muse_tokenizer --shard FIRST.gguf --mode conversation < lines

it prints the token ids, one a line, as the engine would tokenize plain text,
a rendered transcript with its markers, a whole prompt (system and user, the
generation prompt opened; SYSTEM may be empty), and a conversation the command
line builds (each line a role, a tab and the text, with `\n` for a newline;
the think mode is `DS4_THINK_MAX`). `tests/test_muse_chat.py` compares each
with the tokenizers library and the file's own template.

### `test_mxfp4_dot.c` (`make mxfp4-dot-test`)

The GGUF MXFP4 block layout and the scalar reference dot product.

### `test_norm_half.c` (`make test-norm-half`)

The weighted RMS norm that also writes its rows as half
(`ds4_gpu_rms_norm_weight_rows_half_tensor`, `kernel_rms_norm_mul_f32_4_h` in
`core/core_norm.metal`), for the projections on the core that read those
halves through `ds4_gpu_core_mm_rows_have_half` instead of converting the
rows again. Its promise is bit-identity, so every check is bit for bit:

1. The float rows not the weighted kernel's (another expression, another
   order of the sums): against `ds4_gpu_rms_norm_weight_rows_tensor` on the
   same rows, at the widths the families normalize (4096, 6144, 7168) and the
   row counts prefill runs (1, 9, 32, 33, 901, 2048, 3400, 4096).
2. The halves not those floats converted, or at another row's offset: against
   `(half)` of every float, which `test-core-mm` (10) shows is the core's own
   conversion bit for bit.
3. Values left unwritten: both outputs are filled with a NaN poison first.
4. Writes past either output: a sentinel after each must survive.

### `test_q4k_dot.c` (`make q4k-dot-test`)

The Q4_K block layout, its scale extraction and the dot product.

### `test_q8_0_mv_tok.c` (`make test-q8-0-mv-tok`)

The Q8_0 decode matvec for two to eight tokens, against the one-token kernel.

An MTP verify is a two-token call. The one-token Q8_0 kernel takes its token
from the grid, so it would read the matrix once per token, and the
`mul_mv_ext` kernels the multi-token calls used instead reached a fraction of
the bandwidth on the M5. `kernel_mul_mv_q8_0_f32_tok<T>` loads
each block once per step and applies it to every token, with the one-token
kernel's K walk and reduction tree.

The ways it can be wrong, each checked:

1. A token's output computed from another token's input, or with the wrong
   row, block or lane stride. Because the K walk and the reduction tree are
   the one-token kernel's, every token's output must equal, bit for bit, a
   one-token call on that token's input alone. That also proves the kernel
   ran: `mul_mv_ext` rounds differently.
2. Rows past the last output written, or rows left unwritten when the output
   count is odd (two rows per simdgroup): odd shapes, and a sentinel after the
   output that must survive.
3. A tail of blocks lost when the block count does not fill the stride the
   simdgroups cover (3 blocks, 129 blocks).
4. The rollback not rolling back: with `DS4_METAL_DISABLE_Q8_MV_TOK=1` the
   same call must still be right against fp64 (to half precision where the
   width sends it to the matmul that rounds its input to half).
5. Plain wrong arithmetic: every output against an fp64 reference of the
   dequantized weights.
6. The strided output (`kernel_mul_mv_q8_0_f32_tok<T>_s`, row t's outputs at
   t * stride of a row wider than the outputs, as a rank's heads of q_b land
   in decode's full-width rows): a row at the wrong stride, rows bleeding into
   the floats between them, or arithmetic that is not the plain kernel's.
   Each row must be the one-row K-slice call's bit for bit, on a K-slice where
   the width allows one, with every float between the rows and after the last
   untouched.

`--bench` times the one-token call, the new kernel and the rollback at the
GLM-5.3 KDA and output-head shapes.

### `test_qwen4_kernels.c` (`make test-qwen4-kernels`)

Every Qwen3.8-Flash-Next GPU kernel, at the release and mini model shapes,
against a double-precision reference. `make test-qwen4-q2` runs it again with
`DS4_TEST_QWEN4_MV_EXACT=1`. `make test-qwen4-kernels` runs it a second time
under `DS4_METAL_DISABLE_QWEN4_ROWS_FORMS=1`: the combine rows and HC mix rows
cases then hold the forms before the rows forms (the one-row matvec with its
add, a row on the grid's second axis; the gate mix a row on the grid's second
axis at five to eight rows, the pairs being `qwen4_graph_hc_mix`'s split
before the call) to each row alone, as the first run holds the rows forms.
Each case first checks that `ds4_gpu_qwen4_rows_forms_disabled` reads as the
environment sets it, and the HC mix rows case checks at every row count that
`ds4_gpu_qwen4_hc_mix_rows_takes`, the predicate the gate mix's wrapper
chooses by, takes the rows form at five to eight rows in the first run and
at no count under the switch. The combine, shared expert and n-gram
convolution choices have no read-only predicate to ask, so those cases show
the bits, not which kernel ran. The delta-net front and n-gram convolution
rows cases call their rows kernels directly and run the same in both; what
the switch takes back at those sites is the session batch's choice of call.

Each rows case's guard row has two patterns. Outputs the call only writes
start as NaN (0x7fc0dead). Inputs past the last row hold 127.25, and a
buffer the call reads and adds into (the residual of the combine and n-gram
convolution cases, the delta-net front's qkv rows) holds 17.25 there. A row
computed past the last would read finite values and write a finite one, so
the guard no longer equals its own pattern, and every guard word is
compared.

The dense rows forms (`dense_rows_forms`) are forms of the session batch's
dense projections, each with its own switch (HC down two outputs a
threadgroup is the default, the qkv+gate join the default on an M5, the gate
mix at eight simdgroups on the M5 Ultra). The default run checks every form; `DS4_TEST_QWEN4_DENSE_ROWS_ONLY=1`
checks and then times only the forms whose switch is set (all of them when
none is), and `make test-qwen4-kernels` runs it once a switch value. Each
check calls the form with its variant named, so it does not depend on the
default. Each check computes rows 0
to T-1 alone through the one-row call into a poisoned buffer, then the form
at T rows (2 to 8) into another, and compares every word, the gaps and the
rows past T included. Each timing figure is the best of five measurements of
ten calls, every form of a line timed in the same run.

- HC down rows (`DS4_METAL_QWEN4_HC_DOWN_NR0=2|4` selects the timed values):
  `ds4_gpu_matmul_f16_rows_exact_nr0_tensor` at 10240 -> 320 with one, two
  and four outputs a threadgroup (a set switch checks one and its value),
  rows at a stride of 323 floats, against `ds4_gpu_matmul_f16_tensor` a row
  at a time. Wrong if a grouping's compiled sum differs from the one-row
  kernel's (fast math may contract another way at another grouping), or a
  threadgroup writes outside its outputs. Line:

      timing: qwen4 hc down rows 10240->320 T=N: nr1 A us[, nr2 B us][, nr4 C us] a call (best of 5 x 10)

- qkv+gate join (`DS4_METAL_QWEN4_QKV_GATE_JOIN=1` selects it): lin_qkv 2560 -> 10240
  and lin_gate 2560 -> 6144 as two `ds4_gpu_qwen4_matmul_q8_0_tensor` calls
  against a row at a time, then `ds4_gpu_qwen4_q8_pair_tensor` (one
  `kernel_core_q8_concat_tok<R>` dispatch) against the two calls, both
  outputs. Where the pair refuses (an M3 Ultra past one row) both outputs
  must stay poisoned and the line says the join refused. Wrong if a
  threadgroup takes the wrong matrix or output, or the joined dispatch's
  rows differ from the separate calls'. Line:

      timing: qwen4 qkv+gate join 2560->10240+6144 T=N: two calls A us, joined B us a call (best of 5 x 10)

- Gate mix simdgroups (`DS4_METAL_QWEN4_GATE_MIX_NSG=8|16` selects the timed values): the
  hyper-connection gate mix at 2560 x 4 x 320, F16 up weight, under
  `DS4_QWEN4_HC_QUAD=1` so the three- and four-row forms run on any GPU (five to eight rows only where the rows forms are on), with
  8 and 16 simdgroups a threadgroup (a set switch checks its value) against 4,
  the reference made in the same run, each through
  `ds4_gpu_qwen4_hc_gate_mix_nsg_tensor` with the count asked. A size the
  kernel cannot hold is refused there, and the default call then runs 4 and
  says so once on stderr. Wrong if an
  output's sum depends on which simdgroup or threadgroup computes it, or the
  shared prologue is read before every thread has written it. Line:

      timing: qwen4 hc gate mix 10240x320 T=N: nsg4 A us[, nsg8 B us][, nsg16 C us] a call (best of 5 x 10)

Before its other checks it checks and then times Qwen3.8's routed-expert
stage as the session batch ran it before the one-walk gate/up below
(`routed_experts_rows`; `DS4_QWEN4_MOE_DIRECT_ROWS=0` still takes it):
`ds4_gpu_core_moe_mv_mid_tensor` and `ds4_gpu_core_moe_mv_down_tensor` with
the shared expert as slot 11 of each row, or at two and three rows on an M5
the direct mid (`ds4_gpu_core_moe_mv_mid_direct_tensor`). Q4_K gate/up, MXFP4 down and a Q8_0 shared expert at 2560 x 640,
synthetic weights, 88 experts in the arena, in three patterns: `same` (every
row the experts of row 0), `disjoint` (rows 0 to 7 take experts 0-9, 10-19,
... 70-79, none shared between rows or repeated within one) and `random`
(each row ten distinct experts from a fixed-seed draw over the 88).

The check (`check_routed_rows`) runs each of rows 0 to 7 alone through the
one-row call, then the stage at 2 to 8 rows on the rows placement
(`row_groups`, `docs/SHARED_GPU_LAYER.md`), on the placement before it
(`DS4_GPU_TEST_ROUTED_ROWS_OFF`, what `DS4_METAL_DISABLE_QWEN4_ROUTED_ROWS=1`
takes), and where the direct mid runs, on the rows placement with the
ordinary gate/up as well, and compares every word of gate/up and down with
the one-row results, failing at the first that differs. The ways it can be
wrong: a threadgroup that reads its row, slot or row group from the wrong
grid axis (a row's sums land in another row's place, or a row group is never
run and keeps the poison); the shared slot's row groups counted when there
is no shared slot, or a routed slot taken for the shared one; a row's sum
computed on other lanes or geometry than the one-row call's (its bits
differ); a write past the rows of the call. Outputs are poisoned
(`0x7fc0dead`) for nine rows before each call and the ninth must stay
poisoned; the input's rows past the call hold `127.25`. It also checks that
`ds4_gpu_core_moe_routed_rows_disabled` reads the environment.

Each figure of the timing (`time_routed_experts`) is the best of five
measurements of ten calls, at 1, 2, 4 and 8 rows, at 2 to 8 rows on the rows
placement and beside it the placement before; the random pattern prints its
distinct count. Lines:

    Qwen3.8 routed experts: one row's 10 selected experts occupy X MB (...), the shared expert Y MB (Q8_0); synthetic weights, ...
    Qwen3.8 routed experts (Q4_K gate/up, MXFP4 down, shared slot), N rows, PATTERN experts: U us a layer (one row V)[, placement before B][, D distinct experts][, gate/up through mv_mid_direct]
    Qwen3.8 shared expert as slot 11 of the routed kernels, N rows, random experts: U us a layer
    Qwen3.8 shared expert through its rows form, N rows, random experts: U us a layer (routed without the slot A us, shared gate/up/SwiGLU and Q8_0 down rows B us)

The last pair times the candidate of reading the shared expert once: the
routed kernels without the slot, then
`ds4_gpu_shared_gate_up_swiglu_q8_0_rows_scalar_tensor` (one row's kernel at
one row, `kernel_core_shared_gate_up_swiglu_q8_0_tok<T>` at two to eight) and
the Q8_0 down through `ds4_gpu_qwen4_matmul_q8_0_tensor`'s rows form. The
timing checks nothing and runs on an arena block it hands back afterwards.
The shared rows form splits a row's dot over other lanes than the slot's
`core_row_dot`, so its bits are not the slot form's: the pair measures the
candidate, not a form the batch can take as it stands.

After the check above it holds the gate/up that walks each expert once for
every row that picked it (`check_direct_rows`:
`ds4_gpu_core_moe_mv_mid_direct_rows_tensor`, the engine's default at two
and three rows on an M5, `DS4_QWEN4_MOE_DIRECT_ROWS=0` there for the forms
before, `=N` to run it up to N rows) to `ds4_gpu_core_moe_mv_mid_tensor` at the same rows, which the
check above holds to the one-row call: 2 to 8 rows, one and two rows a
simdgroup, with the Q8_0 shared slot and without it (a tensor rank that
does not hold the shared expert), in five patterns: same, disjoint and
random as above, half shared (row t takes experts 5t to 5t + 9, so
neighbouring rows share five and an expert serves up to two rows) and
masked (the random pattern with every third pair -1 and some past the
experts, as a tensor rank's masked selection). With `same` an expert serves
all eight rows, so a threadgroup runs its pairs in two passes of four.
Every word of the output, poisoned for nine rows first, is compared; then
it must decline, output untouched, at one and nine rows, a non-Q4_K
gate/up and three rows a simdgroup. Wrong if a threadgroup other than an
expert's first pair also walks it (a row's sums written twice is harmless,
but one never written keeps the poison), a pair is left out of the ballot
(a word past the first 32 pairs, a fifth pair of one expert), a pair's sums
leave the shared walk's lanes or order, or the shared slot is counted when
the call has none.

Its one-row fusion cases hold the two fused one-row dispatches to the
dispatches they replace, word for word, at Qwen3.8's shapes, and run in the
default pass (`check_down_reduce` after the routed-expert stage,
`check_gdn_one` after the linear front rows case);
`DS4_TEST_QWEN4_ONE_ROW_FUSIONS=1` runs only these two and exits;
`DS4_TEST_QWEN4_EXPERT_ROWS=1` runs only the routed-expert stage and
`check_down_reduce` and exits.
Outputs the calls only write start as NaN (0x7fc0dead) with 17 guard words
of it past the end, buffers read and written in place (the residual, qkv,
the convolution history, the state) carry 17.25 there, the delta-net's
input and gate rows 127.25, and every word, guards included, is compared.

- Routed down + slot sum + hyper-connection add, 1 to 8 rows
  (`ds4_gpu_core_moe_mv_down_reduce_tensor`, the engine's default at one to
  eight rows; `DS4_QWEN4_DOWN_REDUCE=0` at one row and
  `DS4_QWEN4_DOWN_REDUCE_ROWS=0` at two to eight run the two dispatches): MXFP4 down
  640 -> 2560 for ten slots and a Q8_0 shared slot,
  four streams, against `ds4_gpu_core_moe_mv_down_tensor` then
  `ds4_gpu_core_moe_reduce_tensor` at the same rows, comparing `part`, `blk`
  and R (each sized for eight rows and the guard, so rows past the call must
  stay as they were) at three positions a row count in turn (new
  activations, experts, weights, gates and inject partials each, the
  residual carried), on the generic pipeline (two output rows a
  threadgroup) and the specialized one at one, two, three and four (three
  leaves the last threadgroup one row, so the rows past the end are skipped)
  and at the default for the row count (two at one to three rows, four at
  four to eight) (`DS4_QWEN4_MOE_MV_SPECIALIZE`, `DS4_QWEN4_DOWN_REDUCE_NR`,
  and `DS4_QWEN4_MOE_MV_NR` for the down it is held to; at one row with
  `DS4_QWEN4_DOWN_REDUCE_NR` unset the one dispatch takes
  `DS4_QWEN4_MOE_MV_NR` when it is set, as the one-row down did before it,
  and two when it is not), with
  `DS4_QWEN4_MOE_DOWN_PREFETCH=1` so the prefetch down runs on any GPU. The
  experts are random MXFP4 blocks, each expert its own; row t of a position
  takes the next ten. Then it must decline, outputs untouched, without a
  shared slot, at nine rows and under `DS4_QWEN4_MOE_DOWN_PREFETCH=0`. Wrong
  if a slot's dot leaves the down kernel's lanes, order or pragmas (the
  output rows of a simdgroup share their activation loads, not their sums),
  the slot sum or the add contracts another way, a slot reads another slot's
  or another row's expert, activations, weights, gate or inject partials, an
  output row of a threadgroup's rows is left unwritten (NaN stays), or the
  reduce reads the slot values before every slot has written them.
- Delta-net one row a key head (`ds4_gpu_qwen4_gdn_one_tensor`,
  the engine's default at one row; `DS4_QWEN4_GDN_ONE=0|1` there): 16 key heads, 48 value heads,
  128, a convolution of 4, 2560 inputs, F32, Q8_0 and F16 alpha and beta, at
  96, 256 and 1024 threads (`DS4_QWEN4_GDN_FRONT_THREADS`; 96 is the
  narrowest the wrapper takes), six positions in
  turn so the three-row history turns over twice. Stage 1 (front and scan)
  against `ds4_gpu_qwen4_gdn_front_tensor` then `ds4_gpu_qwen4_gdn_scan_tensor`:
  convolved qkv, decay, beta, history, state and the scan output; then
  `ds4_gpu_qwen4_gdn_out_tensor` on both and the gated output. Stage 2 (all
  three) against the three dispatches: the same five and the gated output.
  Then it must decline, outputs untouched, under `DS4_QWEN4_GDN_NSG=2`. The
  case clears `DS4_QWEN4_GDN_NSG` and `DS4_QWEN4_NO_GDN_R4` first. Wrong if
  the scan reads q, k, v, decay or beta before the front's barrier, a value
  head is scanned by another key head's threadgroup or not at all, a scan
  row or the norm leaves the dispatch's lanes or order, or the norm reads
  the scan output before every simdgroup has written it.

`QWEN4_FUSE_TIME=1` adds one timing line to each case, each figure the
median of seven batches of forty calls (after three batches not counted),
in microseconds a call, on the device's default settings:

    timing: qwen4 one-row down+reduce 640->2560, 10 slots + shared: down and reduce A us, fused B us a call (median of 7 x 40; fresh experts: a pool of 90, ten a call, each expert and shared expert reused after 9 calls)
    timing: qwen4 one-row delta-net 16/48/128, F32 alpha/beta: front, scan and gated norm A us, front+scan and the gated norm B us, all three in one C us a call (median of 7 x 40; 9 layers' weights, histories and states in turn)

The down's weights turn over each call: call c takes experts 10(c mod 9) to
10(c mod 9) + 9 of a 90-expert pool and the shared expert c mod 9 of nine,
so nothing is read again within eight calls (78 MB of experts and 16 MB of
shared experts in turn). That much may still sit in a system-level cache,
so the figures are a like-for-like comparison, both arms reading the same
rotation, not the cost of weights from memory. The delta-net line turns
over nine layers' weights, convolution histories and states (3.1 MB of
state a layer) the same way for every arm. Where the fused call declines on
the device the line says so instead.

`QWEN4_EXPERT_ROWS_TIME=1` times the routed experts of 1, 2, 3, 4, 6 and 8
rows after `check_down_reduce` (in the default pass or under
`DS4_TEST_QWEN4_EXPERT_ROWS=1`), each figure the median of seven batches of
forty calls after three not counted, in microseconds a call with the GB/s
of the weights the call reads (distinct experts times 1.843 MB of Q4_K
gate/up or 0.870 MB of MXFP4 down, plus the Q8_0 shared expert's 3.48 or
1.74 MB), on the device's default settings except where a figure names
one:

    timing: qwen4 expert rows: us a call, median of 7 x 40, ... (header)
    timing: qwen4 expert rows T=N mid: shipped[ (direct)] A us G GB/s, walk B us G GB/s | direct rows nr1 C us G GB/s, walk D us G GB/s | direct rows nr2 E us G GB/s, walk F us G GB/s | every row the same ten: shipped A' us G GB/s, direct rows nr1 C' us G GB/s
    timing: qwen4 expert rows T=N down: shipped A us G GB/s, walk B us G GB/s; reduce C us, reduce floor D us; down and reduce E us G GB/s | one dispatch nr1 F us G GB/s, one dispatch nr2 H us G GB/s, one dispatch nr4 I us G GB/s

`shipped` is the form the engine took before this change (the two- and
three-row direct gate/up on an M5, otherwise `ds4_gpu_core_moe_mv_mid_tensor`;
the prefetch down; `kernel_core_moe_reduce`); `direct rows` is
`ds4_gpu_core_moe_mv_mid_direct_rows_tensor` at one and two rows a
simdgroup (it declines at one row and the line says so); `one dispatch` is
the down with its reduce at `DS4_QWEN4_DOWN_REDUCE_NR` 1, 2 and 4 (the generic
pipeline off an M5 always takes two). A `walk` is the same entry under
`DS4_GPU_TEST_MOE_WALK`: its grid and weight loads with nothing computed,
so walk against kernel splits a figure into reading and decoding; the
reduce floor is the reduce's grid reading one partial an output. Fresh
experts: a pool of 240 random experts (651 MB), row t of call k takes
experts 10(kT + t) to 10(kT + t) + 9 of it, so an expert is read again
only after the whole 651 MB has been read in between;
the shared expert is one of eight in turn. `every row the same ten` gives
all rows call k's ten experts, the case where walking an expert once for
all rows pays most; its GB/s counts those ten once.

The run that set the defaults (the Studio alone, 2026-11-15, job log
`qexp-time-1115-194259`, us a call a layer, fresh experts): gate/up, the
form before (its walk) against the one-walk form at one / two weight rows
a simdgroup: 2 rows 66.0 (55.0) against 62.0 / 75.4; 3 rows 93.5 (71.5)
against 83.3 / 100.4; 4 rows 93.9 (84.9) against 106.2 / 126.3; 6 rows
134.8 (120.7) against 154.0 / 179.2; 8 rows 174.3 (155.7) against 199.3 /
232.5, so the one-walk form is the default at two and three rows only.
Down and reduce against one dispatch at one / two / four rows a
threadgroup: 1 row 34.2 against 30.9 / 28.4 / 30.2; 2 rows 44.8 against
47.4 / 40.5 / 41.3; 3 rows 58.3 against 64.5 / 53.0 / 53.4; 4 rows 71.0
against 82.8 / 66.2 / 63.7; 6 rows 96.4 against 116.8 / 90.9 / 83.8; 8 rows
122.5 against 151.4 / 116.3 / 103.9, so one dispatch at two rows a
threadgroup is the default at one to three rows and at four from four to
eight.

Its rows fusions hold Qwen3.8's attention projections in one dispatch
(`ds4_gpu_qwen4_q_multi_gemv_tensor`, q's Q8_0 matvec beside the k, v and
indexer rows) to q's own call (`ds4_gpu_qwen4_matmul_q8_0_tensor`) and the
multi-gemv (`ds4_gpu_qwen4_multi_gemv_tensor`), word for word with poisoned
outputs and a guard, at q 12288 and 6144 wide, with k/v/iq/ik all Q8_0 and
mixed with F16 and BF16, at 1 to 8 rows: three and four under the cap 4, five
to eight under a window's cap 16, as `qwen4_graph_attention` takes them with
`DS4_QWEN4_Q8_PAIR_ROWS8`. Each line gives the values that differ and both
forms' time a call:

    q joined gemv 2560->Q Q8_0 with k/v/iq/ik types A/B/C/D, N rows: 0 of M values differ; fused F us a call, unfused U us a call

Its verify-attention case runs a verify's rows through the core decode
attention against the one-row call at each row's position, byte for byte,
with key splits (`main` sets `DS4_QWEN4_ATTN_SPLIT_KEYS=8`, so a few dozen
keys cross several split widths). The ways it can be wrong:

1. A row's splits sized from the call's last row: a row whose own key count
   gives another width sums its softmax in another order (a two-row verify at
   83 parted from the one-row step at 83).
2. The merge walking the call's split count for a row with fewer.
3. A row of one split, written by the decode, overwritten by the merge from
   partials it never wrote (the outputs start poisoned).

It runs every position from 1 to 48 and two to four rows, at Qwen3.8's
attention shape (24 q heads, 2 kv heads, 256) and a narrower one (8, 2, 128).

Its F16 rows case (`DS4_TEST_QWEN4_F16_ROWS_ONLY=1` alone) runs
`ds4_gpu_matmul_f16_rows_exact_tensor` at 1-4 rows against
`ds4_gpu_matmul_f16_tensor` a row at a time, every output compared bit for
bit, at Qwen3.8's HC down projection (10240 -> 320) and 10240 -> 333,
2560 -> 1024, 4096 -> 512 and 4096 -> 1024, with the one-row kernel's layout
forced to one output a threadgroup, two, and four
(`DS4_METAL_PLAIN_MV_NR0`). The ways it can be wrong:

1. A row's output apart from the one-row call's (the rows kernel's outputs a
   threadgroup not the one-row kernel's): every output, inputs with values
   4,096 times larger and 2^-30 smaller among them.
2. A write past a row or into the gap of a wider stride: outputs poisoned with
   NaN, the stride three wider than the row, a guard after the last row.
3. One row taken (the function's floor is two) or a one-output shape taken
   under `DS4_METAL_DISABLE_F16_ROWS_EXACT_LAYOUT=1`: refused with the output
   untouched.

Its linear front rows case runs `ds4_gpu_qwen4_gdn_front_rows_tensor`, the
session batch's delta-net front in one dispatch over a row table, against
`ds4_gpu_qwen4_gdn_front_tensor`, decode's one-row front, run alone on each
session's own buffers in turn, at Qwen3.8's shape (16 key heads, 48 value
heads, 128, a convolution of 4, 2560 inputs), with Q8_0, F32 and F16 alpha
and beta rows, at 1, 2, 3, 4 and 8 sessions in three patterns: every
session one token (the plain batch), every session a token and its draft,
and every other session a token and its draft (the shape of the batch
that drafts; the test reaches sixteen rows and eight first-token history
snapshots in one dispatch, the batch itself stops at four drafting
sessions, eight rows and four snapshots),
each drafting session with a snapshot buffer of its own. Even sessions'
histories are slots of one pool, odd sessions' buffers of their own, as
the plain batch mixes pool slots with a session's own buffers when the
pool runs short and a drafting session owns its own. The patterns run at
threadgroups of 256 and 1024 threads. Every output is compared word for
word. The ways it can be wrong:

1. A row's front other than the one-row front's code (the batches' old
   projections, convolution and prep rounded the decay 0x3e6af8dc where the
   front gives 0x3e6af8de): every convolved row, decay, beta, history and
   snapshot against the one-row call's.
2. A session's rows read or written at another row (the row table's first
   row misread, a stride of qkv, the input, the decay or the beta wrong):
   each row's inputs are its own random values, and every row is compared.
3. A session's first row taken as its index, or its second row from the
   next session's: two-token entries side by side and between one-token
   entries put each session's first row anywhere from its index to twice
   its index.
4. A write past the batch's last row: the decay and the beta carry one row
   more than the batch, poisoned with NaN, and the convolved rows and the
   input one more row of finite guards (17.25 and 127.25); each must still
   be its pattern word for word.
5. A session's history taken from or written to another session's, or a
   history that is not a pool slot misaddressed: the pool's slots of the
   sessions that own their buffers start poisoned with NaN and must stay
   poison, and every history, slot or own buffer, is compared after the
   step.
6. A token and its draft run as two entries, the snapshot written after
   the wrong token, or into another drafting session's snapshot: each
   drafting session against the one-row front's two-row call with its own
   snapshot, every snapshot buffer poisoned with NaN first.
7. The rows pipeline refused at a width the one-row front runs at: no
   output depends on the width (each alpha and beta dot is one
   simdgroup's `core_row_dot` ending in its own `simd_sum`, each convolved
   channel one thread's, each norm one simdgroup's; the width decides only
   which simdgroup takes which dot), so the 1024 arm pins that the rows
   pipeline runs at the widths the one-row front runs at, the M5's 1024
   included, both set through `DS4_QWEN4_GDN_FRONT_THREADS`.

The same case runs `ds4_gpu_qwen4_gdn_front_window_tensor`, a verify
window's front (each channel's thread convolving it through the rows in
turn, then every row's alpha and beta dots and every row's q and k norms
at once), against `ds4_gpu_qwen4_gdn_front_tensor` over the same rows, the
one-row front taking them in turn, at two to eight rows, with the same
shape, weight types and widths, history snapshots asked after the first,
second and third rows. Every output is compared word for word. The ways
it can be wrong:

1. A row's convolution read from the history as it stood before the
   window, or from another row's raw input already overwritten by its
   convolved value: every convolved row and the history after the window.
2. A norm run before its row's convolution is complete, or a dot or a norm
   left to a simdgroup that never takes it: every convolved row, decay and
   beta, at 256 threads (more tasks than simdgroups from two rows) and at
   1024.
3. A snapshot after the wrong row, or one written for a row the window
   does not have: the three snapshot buffers start poisoned with NaN, and
   at two rows the third must stay poison.
4. A write past the window's last row: the decay and the beta carry one
   row more, poisoned with NaN, and the rows and the input one more row of
   finite guards (17.25 and 127.25).

Its combine rows case (`test_mv_combine_rows`) runs
`ds4_gpu_qwen4_matmul_q8_0_hc_combine_tensor` over 1 to 8 rows, the delta-net
output projection with its hyper-connection add at Qwen3.8's shape (6144 ->
2560, Q8_0, four streams), against the same call on one row at a time, each
row in buffers of its own. From two rows the call runs
`kernel_qwen4_mv_q8_0_hc_combine_tok<T>`, which reads the weight once for
every row (`DS4_QWEN4_COMBINE_ROWS=0` takes the matvec a row back). The ways
it can be wrong:

1. A row's projection apart from the one-row kernel's: another split of the
   blocks over the lanes, or another order of the sums. Every projected
   value is compared word for word.
2. A row's add taken with another row's weights or projection: each row has
   its own random inject partials and residual, and every stream of every
   row is compared.
3. A write past the last row: the projection carries one row more than the
   call, poisoned with NaN; the residual (17.25) and the inputs (127.25) one
   more row of finite guards. A row computed past the last reads finite
   values and writes a finite one, so the projection's and the residual's
   extra rows must still be their own patterns word for word.

Its HC mix rows case (`test_hc_mix_rows`) runs
`ds4_gpu_qwen4_hc_gate_mix_tensor` over 1 to 8 rows at Qwen3.8's shape (2560
wide, four streams, rank 320, F16 up weights) against the same call on one
row at a time, with the one-row kernel prefetched and plain. Five to eight
rows run `kernel_qwen4_hc_gate_mix_rows<T>_f16_pf`, which reads each up
weight once for every row, where `qwen4_graph_hc_mix` had run pairs (four
reads at eight rows) and the session batch's fused FFN mixer the one-row
kernel a row on the grid (eight reads); `DS4_QWEN4_HC_MIX_ROWS=0` takes them
back. The case sets
`DS4_QWEN4_HC_QUAD=1` so the rows kernels run on any device. The ways it
can be wrong:

1. A row's mix apart from the one-row kernel's: another lane stride over
   the rank, another order of the products or the shuffles. Every output
   word is compared against both one-row kernels.
2. A row's activation taken from another row: the activations of all rows
   sit in threadgroup memory side by side, each row's low-rank input its
   own random values.
3. Threadgroup memory too small for eight rows at rank 320 (20 KiB): the
   eight-row arm at the real rank.
4. A write past the last row: the output carries one row more than the
   call, poisoned with NaN, the inputs one more row of 127.25, and the
   output's row must still be the NaN word for word.

Its shared expert rows case (`test_moe_shared_rows`) runs
`ds4_gpu_core_moe_mv_mid_tensor` and `ds4_gpu_core_moe_mv_down_tensor` with
the shared expert as the extra slot over 1 to 8 rows at Qwen3.8's shape (2560
in, 640 wide, ten routed slots), Q4_K gate/up with MXFP4 down and Q8_0
gate/up/down (the core's plain mid and down kernels), the shared expert
Q8_0, against the same calls on one row at a time. From two rows the shared
slot's threadgroups of the first row take every row's dot on each shared
weight row they hold, so the shared weights are read once for the call
(`DS4_QWEN4_MOE_SHARED_ROWS=0` reads them a row at a time again). The ways
it can be wrong:

1. A row's shared dot apart from the one-row call's: every mid and partial
   value of the shared slot, and of the routed slots beside it, compared
   word for word.
2. A row's shared output written to another row's slot, or left unwritten
   by the threadgroups of the later rows that now return: the outputs are
   poisoned with NaN first, so a row nobody wrote stays NaN and fails.
3. A write past the last row: the outputs one row more than the call,
   poisoned with NaN, the input one more row of 127.25 with valid experts,
   and the outputs' row still the NaN.

Its PLE convolution rows case (`test_ple_rows`) runs
`ds4_gpu_qwen4_ple_conv_rows_tensor`, the n-gram convolution of every
session in one dispatch over a row table, against
`ds4_gpu_qwen4_ple_conv_tensor` on each session's own buffers in turn, at
Qwen3.8's shape (10240 channels, a kernel of 4, dilation 3), F32 and F16
taps, 1 to 8 sessions, every session one token, then every other session a
token and its draft with a first-token history snapshot of its own. Each
session's rows run the one-row kernel's body (`qwen4_ple_conv_one`);
`DS4_QWEN4_PLE_ROWS=0` takes the batches back to a dispatch a session. The
ways it can be wrong:

1. A session's convolution apart from the one-row kernel's: every residual
   row, history and snapshot compared word for word.
2. A session's rows read or written at another row, or its two tokens run
   as two entries: one-token and two-token entries side by side, each row's
   inputs its own random values.
3. A session's history taken from or written to another session's: each
   history a buffer of its own reached through the table, each compared.
4. A snapshot written for the wrong token or into another session's buffer:
   every snapshot buffer poisoned with NaN and compared.
5. A write past the last row: the residual one row longer than the batch at
   17.25, the gated and normed inputs at 127.25; a row computed past the
   last adds a finite value, so the residual's row must still be 17.25 word
   for word.

### `test_qwen4_ngram_gpu.c` (`make test-qwen4-ngram-gpu`)

Qwen3.8's GPU n-gram lookup (`kernel_qwen4_ple_rows` through
`qwen4_graph_ngram_rows_gpu`, the GPU round's staging) against the host's
`qwen4_ple_step` and `qwen4_ngram_read`, on a synthetic GGUF whose BF16 table
(1000 rows of 160, sixteen heads of 5 to 565 rows, edge bit patterns in every
row, no two rows alike, so equal rows mean equal ids) is opened the engine's
way and mapped for the GPU. Random histories and tokens at one to eight rows
(the end-of-sequence id, 0 and the largest token among them), then for every
head a case aimed at its first row and one at its last, at a random row of a
random round: the GPU's rows equal the host's word for word, the output past
the last row keeps its poison, and every head's first and last row and the
table's first and last row were reached. A NaN written into a row a round
reaches sets the flag word where the host's read fails with EDOM; the row put
back clears it.

### `test_qwen4_prefill.c` (`make tests/test_qwen4_prefill`)

No target runs it. A real-model replay of mixed prefill and decode, the
sparse boundary included:

    test_qwen4_prefill MODEL PROMPT [MAX_CONTEXT [DUMP_DIRECTORY]]

### `test_qwen4_round.c` (`make test-qwen4-round`, a model test)

Qwen3.8's GPU round, the default, against the cycle with `DS4_QWEN4_ROUND=0`,
on one engine: a code prompt decoded greedily to 192 tokens through
`ds4_session_eval_speculative_argmax` in a fresh session with the round off
and one with the default, first under the depth rule, then at three rows a
cycle (`DS4_QWEN4_MTP_DEPTH=3`). The tokens, the tokens kept each cycle, the
verify and three-row cycle counts and the drafts accepted must be equal, every
verify cycle under the default must have been a round and none with it off
(the first call after the prefill has no draft to verify: it decodes its token
and starts the first round's drafter). The target runs it three times. The
first run leaves the drafter running across the cycle boundary as the round
commits it. The second is given `hashes`: it sets
`DS4_METAL_GRAPH_HASH=1` with a dump prefix of its own, reads the drafts
offered after each cycle (the round's from its token buffer, waiting for the
drafter) and also requires those drafts and each run's per-layer hash lines
(every verify, every layer) to be the same.

Two more arms follow each comparison, both held to the round-off run's
tokens, tokens kept each cycle and drafts accepted. In the first the round is
turned off for one cycle at the eighth cycle or the first after it with a
draft still on the GPU, so the cycle declines and `qwen4_round_settle` reads
the draft before the cycle runs as before; a missing settle would verify the
on-GPU marker as the draft and keep different counts. The second creates two
sessions on the shared session workspace (the engine's
`share_session_prefill_workspace`, which the server sets for batched
sessions and the session batch requires) and decodes three single cycles each
and then one two-session batch through
`ds4_sessions_eval_batch_speculative_argmax_wide`. Every batch must be taken
by the session batch (`qwen4_family_batch_spec_argmax`, its cycle count
against the calls; `DS4_METAL_SESSION_BATCH_LOG=1` prints a refusal's
reason) and, with the round on, must find GPU drafts to settle. Under the depth
rule a sampled request follows (exact sampling, temperature 0.8, top-k 20,
top-p 0.95, one seed, through `ds4_session_eval_speculative` and
`ds4_session_sample` as the server calls them): the same tokens for the same
seed, the same tokens kept each cycle and drafts accepted with the round off
and with the default, and every verify of the default a round; a round whose
host rows or drafts differed would draw differently. The third run is given
`image`: `DS4_QWEN4_FAKE_IMAGE` puts a 4 by 4 image over prompt rows 4 to 19
before the engine opens, and the depth rule and three rows a cycle are
compared as above, each run's position offset required to be the image's
(-12), so a round that staged positions without the image's offset would
differ. Every failure prints the two numbers it compared.

A fresh two-token prompt must keep its target checkpoint and decode when its
live frontier plus one-row prime workspace are one byte short of fitting.
Sixteen one-token prefixes then retain frontiers but have no prime workspace.
Plain and packed eligibility must refuse without advancing any checkpoint or
keeping any newly allocated state, first with no room for the cold arena and
then at one byte short of the complete request. The packed case includes a
proposal that needs both rewind rows and an exact-sampling start snapshot.
Ordered decode must still advance all 16 members.
The packed comparison also asserts that its member counts and rewind logits
agree with the controls without allocating per-member host verify buffers.

Two arms read exact sampling's start snapshot back. The sampled request, at
its end, rewinds with `ds4_session_rewind` to its last start snapshot (the
host's copy of the logits, `snap0_logits_gpu` off in both runs), and a greedy
request under exact sampling (the app's batched default: 96 tokens through
`ds4_session_eval_speculative_argmax`, every verify a round) does the same,
where the round's snapshot copies the pending logit row on the GPU
(`snap0_logits_gpu` required on the round run, off on the round-off run). Each
rewind must keep its state (no replay), the logits put back must hash the same
off and on, and the next 12 tokens (greedy, or sampled from one seed) must be
the same off and on; the greedy arm also requires the argmax put back to be the
token the run took at that position and the tokens after it to be the run's
own. A copy of the wrong row, a missing copy or a stale snapshot puts back other
logits: the hash, the argmax and the tokens after it differ.

Before the runs, every pass prices the n-gram table on its own engine at
262144 context with three sessions (no second model load, no GPU work: the
engine's memory sum and its guard called directly, the engine's fields put back
after): where the round keeps the table, the guard must count the page-rounded
table inside the resident model, keep it and the three sessions at a ceiling of
exactly their sum with the launch's session bytes reserved, and at one byte
less leave the table out, keep the three sessions and name three in the
refusal. A guard that priced no table, fitted sessions after the table, or
reserved nothing fails it.

Where the round declines (the n-gram table not kept resident, for one), the
test prints `the round declined on this machine` with the engine's reason,
compares a run with the switch on against the round-off run (same tokens and
counts, no rounds) and exits 0. A decline on a machine that keeps the table
resident is a failure in every pass, so the image pass fails if the image makes
the round decline.

### `test_qwen4_vision.c` (`make test-qwen4-vision`)

Dumps the Qwen3.8 vision tower's output for one image;
`tests/qwen4_vision_ref.py` compares it against the HF vision model. The
target is skipped unless `DS4_QWEN4_SNAPSHOT`, `DS4_QWEN4_MMPROJ` and
`DS4_QWEN4_IMAGE` are set.

### `test_qwen_lifecycle.c` (`make test-qwen-lifecycle`)

The server-side draft-scorer lifecycle gate: the stable reuse boundary must
be validated again from the current request's own draft map on every
request, never carried over from the previous one. The lifecycle parses,
renders, tokenizes and scores each request again while the Metal runtime and
the committed prefix stay resident. `make test-qwen-gates` runs it with
`DS4_LC_HASH=1`.

The scenario runs on the multi-turn DeepSeek fixture; a short variant is made
by cutting the transcript before its final User turn, which shrinks the
final-assistant-marker boundary:

    R1 full, cold          -> commit at stable S_full
    R2 full again          -> warm hit over the whole S_full prefix
    R3 short (drift down)  -> boundary shrinks below the commit: must miss,
                              score cold again, commit at the new boundary
    R4 short again         -> warm at the new boundary
    R5 full (drift up)     -> warm on the smaller but still valid commit,
                              then commit again at the larger boundary
    R6 short again         -> boundary shrank below the grown commit: the
                              one-time miss and a new commit at the new
                              boundary (single-slot commit contract)
    R7 short again         -> warm at the boundary committed again

The output must be identical warm or cold. The byte-equality gate compares
the drifted outputs from the reused, resident lifecycle against a fresh cold
lifecycle scoring the same prompt: a stale stable boundary would corrupt the
importance and diverge.

    test_qwen_lifecycle MODEL_PATH [--fixture FILE] [--reuse] [--json]

### `test_qwen_numerical.c` (`make test-qwen-numerical`)

The native C forward pass for Qwen3.5-0.8B, the numerical gate. It uses the
shared forward in `tests/qwen_forward.h` and emits the same JSON as the
Python reference (`tests/qwen_numerical_ref.py`): each layer's GDN recurrent
state, the full-attention softmax scores (score capture), each token's hidden
state, and the top 64 final logits. The target runs both and compares them
with `tests/qwen_parity.py`.

    test_qwen_numerical GGUF_PATH TOKEN_JSON

### `test_qwen_scorer_e2e.c` (`make test-qwen-scorer-e2e`)

The end-to-end native C scorer gate. It runs the real 24-layer forward to
produce the importance vector (not a synthetic one), then runs the selection
and compression algorithm on it: the whole pipeline `probes/sp_scorer.py`
executes (draft forward, greedy lookahead argmax, score capture at each step,
the mean over steps, selection).

1. A forward over the rendered draft prompt's tokens (length S) gives the
   greedy next token (the argmax of the last position's logits).
2. A forward over the prompt and that lookahead token (length S+1) captures
   the last-position (lookahead) query's softmax over the first S prompt keys,
   the maximum over heads for each layer, then the maximum over layers: that
   step's importance vector. A lookahead of several steps repeats this,
   appending the argmax each time, and averages the steps' vectors.
3. `scorer_select()` on the mean importance gives the chunks, the selected
   spans and the compressed text.

The Python oracle (`tests/qwen_scorer_e2e_ref.py`) does the same with the same
forward (`run_forward` of `tests/qwen_numerical_ref.py`) and selection, and the
parity harness (`tests/test_qwen_scorer_e2e_parity.py`) compares the two byte
for byte.

    test_qwen_scorer_e2e GGUF FIXTURE

FIXTURE is JSON with `prompt`, `draft_ids`, `offsets`, `messages`,
`lookahead`, `pool`, `chunk`, `keep` and `delimiter`.

### `test_qwen_scorer_parse.c` (`make test-qwen-scorer-parse`)

Parses a rendered target prompt with the native scorer parser and dumps the
semantic messages, the draft mapping, the token ids and the stable-token
count as JSON. The parity harness (`tests/test_qwen_scorer_parse_parity.py`)
compares it against the reference implementation in `probes/sp_scorer.py` on
every case in `tests/fixtures/qwen_scorer_parse/`. `probes/sp_scorer.py` has
no HY4 parser, so `tests/qwen_scorer_parse_ref.py` adds one beside it for the
`hy4-*` cases, which are rendered from HY4's GGUF chat template.

    test_qwen_scorer_parse MODEL PROMPT_FILE [--plain-system SYS]
        [--syntax auto|deepseek|glm|qwen|hy4]

The harness needs the draft GGUF and a Hugging Face snapshot of its
tokenizer (`transformers`), by default `gguf/Qwen3.5-0.8B-Q4_K_M.gguf` and
`gguf-tools/data/qwen35-08b` under `ds4/`:

    python3 tests/test_qwen_scorer_parse_parity.py [MODEL] [SNAPSHOT]

### `test_qwen_scorer_select.c` (`make test-qwen-scorer-select`)

The native C implementation of the scorer's selection and compression
algorithm, the selection gate. It takes a captured importance vector (one
float a draft token), the parsed message ranges and each token's byte
offsets, and produces the same chunks, selected spans and compressed text as
`probes/sp_scorer.py`. It uses the shared algorithm in
`tests/qwen_scorer_select.h` (the same code as the end-to-end scorer gate);
the Python reference (`tests/qwen_scorer_select_ref.py`) does the same
arithmetic, and the parity harness (`tests/test_qwen_scorer_select_parity.py`)
compares the two byte for byte.

    test_qwen_scorer_select IMP_FILE PROMPT [--pool P] [--chunk C]
        [--keep K] [--delimiter D] [--offsets F] [--messages M]
        [--structural S]

### `test_qwen_template.c` (`make test-qwen-template`)

The Qwen3.5 chat-template renderer. It prints the model's
`tokenizer.chat_template` metadata and the rendered one-shot and serialized
user prompts as a JSON object. The parity harness
(`tests/test_qwen_template_parity.py`) compares the renderings against
`transformers.apply_chat_template` and checks that the template's identity is
pinned to the official snapshot.

    test_qwen_template MODEL [--system SYS] [--content CONTENT | TEXT]

### `test_qwen_tokenizer.c` (`make test-qwen-tokenizer`)

Qwen3.5 tokenizer parity. It reads the model's metadata only (no weights),
tokenizes the text (raw BPE, or aware of the rendered chat's special tokens),
and prints a JSON object with the token ids and each token's UTF-8 byte
offsets. The parity harness (`tests/test_qwen_tokenizer_parity.py`) compares
it against the HF fast tokenizer on the official snapshot.

    test_qwen_tokenizer MODEL [--rendered] TEXT...

The harness takes `--case qwen|hy4` (default `qwen`), then optional MODEL and
REFERENCE paths. The `hy4` case (`make test-hy4-tokenizer` with
`DS4_HY4_MODEL` naming the HY4-Flash GGUF and `DS4_HY4_TOKENIZER` naming
`tencent/Hy4-flash`'s `tokenizer.json`) checks HY4-Flash through the same
binary against Tencent's tokenizer, loaded with `tokenizers`. The GGUF spells
its 24 marker tokens with the `:6124c78e` tag where `tokenizer.json` writes
`:opensource`; the two vocabularies agree on every other id, so the harness
renames the reference's added tokens to the GGUF spelling before comparing.
Its inputs cover digits, CJK with full-width punctuation, letters glued to
CJK (where the DeepSeek V4 approximate split disagrees), contractions,
whitespace runs, tabs and newlines, symbols and emoji, mixed scripts, URLs and
code, every class of the 832 tokens the GGUF types CONTROL or USER_DEFINED
(chat, think, tool, image, video, fim, pad, EOT, placeholder; each must be one
id, as Hugging Face matches every added token), and near-misses of those
markers that must stay plain text, such as `hy_place▁holder▁no▁814`, which is
not a token. Reference offsets are per
character, so native byte offsets are widened to whole characters before the
offset comparison; ids, round trip and contiguity are compared exactly.

`tests/hy4_marker_texts.txt` holds those 832 token texts, one per line in id
order, read from the HY4-Flash GGUF header (`tokenizer.ggml.tokens` where
`tokenizer.ggml.token_type` is CONTROL or USER_DEFINED). `ds4_server_test`
loads it as the escape list the server otherwise takes from the engine, and the
`hy4` case fails unless it equals Tencent's added tokens in id order.

### `test_qwen_yarn.c` (`make test-qwen-yarn`)

The gate for the draft's optional static YaRN table (`ds4_qwen_config.h`),
the arithmetic that lets the Qwen3.5 spec-prefill scorer run past the 262144
positions its GGUF declares. That file carries no rope scaling at all, so
plain high-theta rope is correct inside the declared window and every
position past it is raw extrapolation until a factor stretches the pairs.

Pure arithmetic: no model, no GPU, so it runs in every build. Its reference
is a transcription of `qwen4_rope_configure()` (in
`models/qwen4/ds4_qwen4.c`). The draft and the Qwen3.8 target must agree on
this recipe, so drift between the two implementations is a failure, not a
note. `make test-qwen-gates` runs it too.

### `test_session_state.c` (`make test-session-state`)

Exercises the private session bookkeeping without loading a model. The GPU
build (`make tests/test_session_state_gpu`) also runs a speculative rollback
through the real pooled-indexer kernel. It also holds the driver's
leader-alone refusal (`ds4_session_tp_alone_allowed`): no reason lets the
leader go alone, a family's reason keeps it on every rank, and the line is
said once under the family's leader-alone name.

### `test_spec_prefill_limits.c` (`make test-spec-prefill-limits`)

The gate for the two bounds spec prefill puts on itself: the cost ceiling
that refuses prompts too large for the draft to pay for, and the draft window
that follows the context the target actually serves. `make test-qwen-gates`
runs it too.

Part 1 is offline: the option defaults, the command-line parsing, and how
`resolve_paths` picks the draft window. It builds synthetic GGUF headers
rather than shipping the 435 MiB draft.

Part 2 needs the real draft model, because the ceiling is checked after the
backend is known to be viable. It costs nothing extra: the ceiling fires
before any scoring work.

    test_spec_prefill_limits [DRAFT_MODEL]

### `test_spec_prefill_native.c` (`make test-spec-prefill-native`)

The gate for the native backend wired into `ds4_spec_prefill`.
`make test-qwen-gates` runs it too, once more on
`tests/spec_prefill_qwen_long.txt` with `--syntax qwen`.

Part 1 (no GPU) is the front end's contract: the native lifecycle is the only
backend; the worker flags `--spec-prefill-mlx`, `--spec-prefill-native`,
`--spec-prefill-scorer` and `--spec-prefill-python` no longer match; the GGUF
model default fills an unset model; an unavailable backend fails open as a
clean skip with `backend_unavailable`.

Part 2 (Metal): `ds4_spec_prefill_compress()` in native mode must produce
output byte-identical to driving `ds4_qwen_lifecycle` directly with the same
policy, twice in a row (the resident second run stays byte-identical), and
must fail open cleanly when the model file is absent.

    test_spec_prefill_native MODEL_PATH [--fixture FILE]

### `test_spec_prefill_no_backend.c` (`make test-spec-prefill-no-backend`)

The contract for every binary that links without the native lifecycle
object. This binary leaves out `ds4_qwen_lifecycle.o` on purpose, so the
linker resolves the weak accessor stub in `ds4_spec_prefill.c`.
`make test-qwen-gates` runs it too.

The contract (pure C, independent of the OS):

- the accessor resolves to NULL;
- `resolve_paths` disables an enabled front end;
- `compress()` fails open: OK, skipped and `backend_unavailable`, no
  compressed output, no crash, and the same again when repeated;
- the spec-prefill command-line flags still parse, so front ends accept the
  option and simply get the prompt passed through.

It runs on any OS and needs no GPU, no model and no target.

### `test_spec_prefill_syntax.c` (`make test-spec-prefill-syntax`)

The speculative-prefill byte gates for the targets whose role markers are
neither DeepSeek's nor GLM's: Qwen and HY4. A Qwen target renders the same
ChatML grammar the draft was trained on; an HY4 target renders
`<｜hy_start:6124c78e｜>role<｜hy_middle:6124c78e｜>` turns closed by
`<｜hy_end:6124c78e｜>`, with tool results in their own `tool` turns. Without its
branch either transcript fell through to the DeepSeek markers, found no
assistant marker, and reported the whole prompt as eligible, the envelope the
scorer must never touch included. That is a silent misclassification, not a
no-op, so the expected spans are computed independently rather than copied
from the implementation.

The HY4 cases: the span from the first user turn to the generation prompt,
`AUTO` finding HY4 by its leading system turn, a tool turn that comes first
opening the span, and `last_message_only` measuring only a final tool turn,
which comes out as the earlier user turn if tool turns are not recognised.

Pure C and no model: it links `ds4_spec_prefill.o` alone.
`make test-qwen-gates` runs it too.

### `test_spec_prefill_tokenizers.c` (`make test-spec-prefill-tokenizers`)

The gate for the startup tokenizer check in `ds4_spec_prefill.c`. The front
ends refuse to run a draft whose tokenizer disagrees with the target's about
the chat grammar, because the draft would then score a token sequence the
target reads as different text and the compressor would cut at the wrong
bytes. `make test-qwen-gates` runs it too.

Part 1 builds synthetic GGUF headers in `/tmp` and drives every verdict,
including the two that must not refuse: a different pre-tokenizer family (the
documented cross-family draft) and metadata too damaged to judge.

Part 2 is optional: with `--draft` and `--target` it reports the verdict for
a real pair and expects a compatible one. The files are read as metadata
only.

    test_spec_prefill_tokenizers [--draft MODEL] [--target MODEL]
        [--expect match|cross]

### `test_spec_window_depth.c` (`make test-spec-window-depth`)

The verify window's depth rules, stepping alone, the guard, shadows and the
drafter's backlog (`core/ds4_core_spec.c`, SHARED_GPU_LAYER.md, the verify
window), host-only: a fake family over a 32-token vocabulary whose drafts are
kept with a set chance at each position, on a fake clock that charges each plain
step, verify of n rows, draft pass and the step after a verify or a shadow its
set price, and a fake `spec.shadow_draft` that refuses a pass away from the step
being sent. Every run checks that the tokens and positions are the ones plain
stepping gives. The cases, in `main`'s order (each prints a line):

1. Without `DS4_SPEC_WINDOW_SPARE` (in a child process): the pass asks for the
   offered depth alone and nothing is reused. The rest run with it set to 1.
2. Drafts never kept, then always, then never, sampled and greedy: the window
   steps alone (over 0.7 of the tokens), drafts again (under 0.15 alone), and
   steps alone again; a drafter fed only by its draft call never steps alone.
3. Spare drafts: with drafts always kept a stored spare serves the next cycle;
   across rejections a reused draft is the one its position would be drafted;
   a window that holds rounds asks for none; the pass asks for the offered
   depth plus two, at most 7 (`spare 1, offered depth d: ... a Muse pass of
   n rows`); a reused cycle enters the cost table with its pass's time.
4. The cost search: it starts at depth 1, climbs while a depth is faster a
   token, takes the best measured depth, probes one deeper every eighth cycle
   and one shallower four cycles later; on the fake's clock the first verify is
   2 rows and the widest 3.
5. Stepping alone: no depth pays a plain step's rate and no pass runs; a forced
   draft asks the rule's depth, no deeper than the best measured; it comes once
   the plain steps since the last are worth its loss 333 times, after 9 to 65
   plain steps; an inflated first sample of the best depth is measured again
   within 64.
6. Measured prices, eight sessions each under the guard (`cost rule, LABEL:
   ... of plain stepping's tokens a millisecond, ... verifies, ... plain steps,
   ... shadow passes, guard closed N times, N trials`): two stages at the
   brief's prices and at the as-run lines' prices kept 0.45 and 0.73, at least
   0.98; a tensor pair's measured costs, drafting, at least 1.052; two stages at
   a 44.4 ms step kept 0.3, 0.7 and 0.9, at least 0.995, 0.992 and (drafting)
   1.10; two stages at the realised 43.5 ms step and 67.8 / 89.9 / 111.4 ms
   cycles kept 0.7, at least 0.992. With the guard's pause every 32nd step and
   the capped samples (2026-11-15, the fake's clock) the runs printed 0.998,
   0.993 and 1.130 at 0.3, 0.7 and 0.9 and 0.992 at the realised cycles; with
   every window's first verified cycle untimed (the same day) the tensor pair
   reads 1.064. One slow first cycle (`a tensor pair kept 0.9, its first
   verify 200 ms slower`), in one session: a window shaped as V4.1's (steps
   alone, no cost rule, guard or pipeline) at the tensor pair's prices, its
   first verify 200 ms over the warm price, steps alone under 0.2 of the
   first 200 tokens; on 2026-11-16 it read 0.010, and 0.645 with the first
   cycle timed.
7. Shifts in the keep rate, worst of eight sessions: two stages from 0.45 to
   0.9 resume drafting within 400 plain steps, Muse alone from 0.45 to 0.85
   within 150; two stages from 0.9 to 0.45 step alone within 12 verifies, to
   0.6 within 16, Muse alone from 0.85 to 0.45 within 24. The runs of
   2026-11-15 printed 212 plain steps on average (294 at worst) for two
   stages to resume and 36 (127) for Muse alone; with the first cycle untimed
   Muse alone stops after 11.9 verifies on average, 22 at worst.
8. The ring backlog of at most 16 rows: deferred commits give the ring that
   committing every step gives, and plain steps commit only when the backlog
   reaches the feature buffer's rows. The routed backlog in a 16-row buffer
   with the next row guessed ahead: every draft pass reads that ring, no
   capture lands on a held row, and plain steps commit only when the next row
   would land on a held one.
9. Costs alternating every 2,000 tokens over 60,000, sampled with holds and
   with spare drafts: the policy both drafts and steps alone, and the drawn
   tokens and pairs follow the target (chi-square at p = 0.0001).

The last line is `test_spec_window_depth: PASS` or `FAIL`.

### `test_stream_bf16.c` (`make test-stream-bf16`)

The hyper-connection stream's kernels with a bfloat stream
(`docs/SHARED_GPU_LAYER.md`, "Operation 2, 16-bit activations and merged
chains") against the same kernels with a float stream holding the same
values. The bfloat path's contract: each stream value is widened to float
exactly and the arithmetic is the float path's, so an output that is float
equals the float path's bit for bit, and an output that is the stream equals
the float path's value rounded to nearest even, once.

The ways it can be wrong, each checked:

1. A stride or offset off by the element size (2-byte against 4-byte
   addressing of the stream): every output of every call against the float
   path's, at the row counts prefill runs (33 at the core's line, a 968-row
   tail chunk, 2,048 and 4,096-row chunks) and the families' width (4 copies
   of 4,096, GLM-5.3 Flash and DeepSeek V4).
2. The wrong rounding (toward zero, or rounded twice): the stream outputs
   against round-to-nearest-even of the float path's. MSL 8.2 allows either
   mode; the M5 measured nearest even (2026-10-18).
3. Rows past the call written: a sentinel after every output survives.
4. Rows left unwritten: every output is poisoned with NaN first.
5. A float kernel reached with a bfloat stream, or the reverse: the expand
   refuses a bfloat stream in with a float stream out.
6. A widening that is not exact: a bfloat stream widened to float holds the
   values the float path was given, bit for bit.

Qwen3.8's stream (4 copies of 2,560) has kernels of its own (the HC norm with
and without its reuse form, the combine, the MoE reduce that folds the
combine in, the PLE gate and conv, the GPU embedding), each checked the same
way at 33, 968 and 4,096 rows.

7. A pipeline stage's hand-off of a bfloat stream
   (`ds4_gpu_tensor_read_stream_f32` and `ds4_gpu_tensor_write_stream_f32`,
   `core/ds4_core_hc.m`): the floats a reader gets are the stream's bfloats
   widened exactly, and writing them back reproduces the stream bit for bit,
   at an offset too; a tensor that is not a stream reads and writes its floats
   raw; a value that is not a bfloat narrows to the nearest one, ties to even,
   and a NaN stays one. On 2026-10-28 a stage kept its stream float while the
   machine alone kept it bfloat, and the stage's prompt parted from the
   machine alone's at layer 0's FFN norm by that alone.

### `test_tp_commands.c` (`make test-session-state`)

The tensor transport's command plane, compiled inline over socket pairs. Its
select checks run a 16-row prefill select gate (the expert inputs HY4-Flash
sends) through `ds4_tp_big_gate_route`, the route the engine's gate thread
takes: at 2 ranks over the pair's one-way exchange, at 3 over the mesh and
over the ring schedule, each rank's input poisoned first and rank 0's payload
holding a negative zero, a NaN payload and a denormal that a sum would change.
Every rank must end with rank 0's bytes. A select gate must settle on the
heads, cube and ring schedules over RDMA links.

### `test_tp_expert_shares.c` (`make test-tp-expert-shares`)

Uneven expert shares under tensor parallelism: the ranks' routed partials add
up to the whole, whatever split the share table gives.

A slower machine in a tensor pair should take fewer routed experts than a
faster one (`DS4_TP_EXPERT_SHARES`). Each rank computes only the experts it
owns and the partials are summed at the gate, so the one thing that must hold
is: rank 0's partial + rank 1's partial = the layer computed whole. This runs
the routed-expert entry points of both families on synthetic experts (Q4_K at
GLM-5.3 Flash's shapes, MXFP4 at DeepSeek V4 Flash's), once whole and once as
each rank, and checks it. A rank's split is set the way the other Metal MoE
tests set it, `ds4_gpu_tp_init` with no slab.

The ways it can be wrong, each checked:

1. A kernel still deciding ownership by the even rule (rank * n / world)
   while the binding follows the table: experts between the table's boundary
   and the even one are computed by both ranks or by neither. The split here
   is 96 + 192 of 288, so the even boundary (144) and the table's (96) differ,
   and the routes hit experts on all sides of both.
2. The binding still offsetting by the even rule while the kernels follow the
   table: a rank reads another expert's weights. The same check.
3. The boundary expert counted twice or not at all (an off-by-one in
   first/count): the routes include experts 95 and 96 on every token.
4. One path converted and another not: decode (1 row), an MTP verify (2 rows)
   and a prefill chunk (300 rows) take different kernels, and GLM's routed
   experts and DeepSeek's are separate code. DeepSeek's split is 85 + 171 of
   256 against an even boundary at 128.
5. The table never consulted: under the uneven split, rank 0's partial must
   differ from its even-split partial.
6. The even split broken on the way: with no table the partials must still
   add up to the whole.

### `test_tp_link.c` (`make test-tp-token-hello`, `test-tp-dense-shares-hello`, `test-tp-mesh-loopback`, `test-tp-schedules-loopback`, `test-tp-adoption-loopback`)

A physical two-host transport test; it needs no model and no GPU. The targets
run it over loopback. Each phase runs decode gates, a SELECT phase and a
verify block:

1. Decode gates: the 120-gate grid in ascending slot order, an epoch
   pattern in the out slot, the peer's pattern required in the in slot (a
   sum on the mesh, one peer's rows on a pair). A gate whose slot or order is
   wrong shows as the wrong pattern, not as a slower run.
2. SELECT: rank 0 fills (layer, SELECT) and every other rank must find that
   pattern in its rank-0 region of the same slot; rank 0 checks nothing of the
   dummy it receives. A receiver that read its own out slot, or a rank 0 that
   added instead of selecting, fails here.
3. Verify block: a slot list holding ATTN, FFN and SELECT slots, armed as one
   window, with the SELECT slots read as a selection and the others as a sum.
   A window that does not filter its slots per link fails at the first SELECT
   slot on a mesh.

`DS4_TEST_TP_MESH_EXIT` kills a named rank at a decode gate, and
`DS4_TEST_TP_SELECT_EXIT` (`l` for rank 0, `r` for rank 1) kills it at a
SELECT gate; every other rank must fail out of the wait rather than hang.

### `test_tp_mtl_reg.m` (`make tests/test_tp_mtl_reg`)

No target runs it. The direct-registration probe: can Apple's verbs provider
register memory the GPU shares, so a prefill payload is sent from and
received into the engine's own buffers, with no staging copy through the
slab? TN3205 ("Opening a device and mapping memory") registers "page-aligned
memory of arbitrary length using posix_memalign"; a Metal buffer made over
such memory (`newBufferWithBytesNoCopy:`) is the same pages. On 2026-07-06 a
buffer Metal allocated itself was refused.

It makes three registrations of each size, on each device: plain page-aligned
memory, that memory wrapped as a Metal buffer (and written by the GPU first,
so the pages are the GPU's too), and a buffer Metal allocated. No model, no
GPU work beyond a fill, no peer.

### `test_tp_rdma.c` (`make test-session-state`)

Exercises the RDMA completion accounting without a device or a model. It is
also built against the verbs stub as `tests/test_tp_rdma_stub`.

It also holds the SELECT rule against a link between two non-zero ranks: the
link carries no SELECT gate, the window walk steps over the skipped sequence,
and the receive window keeps its depth (the same number of posted receives and
drained sends) across the skip. The verify window's per-link slot filter is
checked through the same predicate the filter uses.

Under the heads, cube and ring schedules a select gate must go the way the
schedule's reductions go, one way from rank 0 over the mesh sockets, though
every link is RDMA: a select taken to the links' RDMA path would leave the
schedule's posted receives out of step. The case runs each schedule at the
smallest world it serves (ring 3, cube 4, heads 5) with RDMA-marked links that
cannot carry a byte, and every rank must end with rank 0's payload bit for
bit (`tests/tp_select_world.h`, shared with `test_tp_commands.c`).

### `test_tp_tcp.c` (`make test-session-state`)

TCP gates must not depend on the requested socket-buffer size.

### `test_vision_attention.c` (`make test-vision-attention`)

The vision encoders' shared attention (`ds4_gpu_vision_attention_tensor`,
`kernel_vision_attention_f32` in `core/core_flash_attn.metal`) against an
fp64 reference.

GLM-5.3 and DeepSeek V4 and V4.1 run it at 16 heads of 64, Qwen3.8 at head
sizes 64 and 72; a screenshot is about 12K rows. The ways it can be wrong,
each checked:

1. A score or value read from the wrong row, head or column (an index or
   stride error in the tiles, the transposed key load, or the P * V sum):
   sampled query rows of every head against fp64, at both head sizes.
2. The tail: rows that are not a multiple of the 32-row query tile or the
   32-key block (1, 7, 8, 31, 33, 100, 4097, 12545). Keys past the end must
   not count, and queries past the end must not be written.
3. Rows left unwritten: the output is poisoned with NaN first and every row
   of every head must come back finite; a sentinel after the output must
   survive.
4. The online softmax losing mass across key blocks (a wrong rescale): inputs
   with a large spread of scores, so the running maximum moves.
5. Heads mixed up: each head's q, k and v are drawn independently.

`--bench` times a 12,560-row, 16-head image (a GLM-5.3 screenshot).

### `test_web_recovery.c` (`make test-web-recovery`)

Exercises the real CDP and HTTP transport against the local fixture server
(`tests/test_web_recovery.py`, which the target runs with this binary).

### `verbs-stub/infiniband/verbs.h` (`make tests/test_tp_rdma_stub`)

Not a test: a stub `infiniband/verbs.h` that mirrors the Apple librdma
surface `ds4_tp.c` uses, where `ibv_post_send`, `ibv_post_recv` and
`ibv_poll_cq` are inline functions in the header over `context->ops` (not the
Linux function-symbol API). It exists so a machine without a verbs stack can
still compile the whole RDMA transport and run the fake-API protocol harness
(`test_tp_rdma.c`). It is not a Linux verbs header and is never installed
into a system include path.
