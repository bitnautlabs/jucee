# A shared GPU layer for every family (proposal, 2026-10-15)

Status (2026-10-18, the end of the phase): every operation two families run is in `ds4/core/` -- its kernels, its
host wrappers and its pipelines -- and what one family alone runs is in that family's folder;
`scripts/layer-guard.baseline` is empty. Every family runs the shared implementation of each operation: the
routed-expert step's three kernel families sit in the core (and the one-row pair's address form, which takes a
streaming cache's experts by GPU address: `ds4_gpu_core_moe_mv_mid_streamed_tensor`, `_down_streamed_tensor`) and each
layer takes the one its format and rows measured
fastest (the expert matvecs for Q2_K and IQ2_XXS, the pair/down kernels for Q4_K under sixteen rows, the dev2 matvecs
for Qwen3.8's 640-wide MXFP4 shape, the expert-grouped tiles for every family's prefill). Three things stay a family's
own, each with the reason under "What is left": V4.1's rotary, Qwen3.8's hyper-connections, the KV caches. "The layer"
below says what lives where.

DeepSeek V4.1's fused decode regions were built on this layer. V4's fused decode kernels and their wrappers moved
here unchanged (2026-10-24: `dsv4_hc.metal` and `dsv4_dense.metal` whole, the fused router and the head norm with
the rope tail), and the core's producers gained an `_rbf16` store (`ds4_gpu_core_store_bf16_begin`), which V4.1
uses in place of nineteen rounding passes a layer. Then V4.1 was put on them: the seam body takes the previous sublayer's pre (V4.1's mix sets the pre its next
sublayer collapses with), the router selects over more than 256 experts in one dispatch, and the fused shared
expert, expands, q/kv pair and norms have `_rbf16` instantiations that store V4.1's roundings -- each the separate
kernels' bits, so a family with those rounding points takes them without a score. That select's 512-wide bitonic
network runs in registers (2026-11-01, `ds4_core_router_sort_regs`): the same compare-exchanges, within a SIMD group
by shuffle and across groups through two alternating threadgroup banks, 11 barriers at 512 threads and 10 at 256
where the threadgroup form took 46. It is opt-in (`DS4_METAL_ROUTER_SORT_REGS=1`): the kernel test timed it faster
on both chips, but V4.1's decode with it and the drafter's head rows (ADDING_A_FAMILY.md) was not measured faster
(`make test-core-router-sort` checks the two bit for bit and times them).

## The problem, measured on main (2026-10-15)

The engine had a GPU interface that every family could call: `ds4_gpu.h` (4,192 lines),
implemented in `ds4_metal.m` (47,245 lines), with kernels under `metal/` (`moe.metal`,
`dense.metal`, `norm.metal`, `flash_attn.metal`, `softmax.metal`, ...). Each family also
had its own Metal files: `ds4_metal_glm53.m` (6,991 lines), `ds4_metal_qwen4.m` (2,951),
`ds4_metal_dsv41.m` (449), and `glm53_*.metal`, `qwen4*.metal`, `dsv4_*.metal`, `dsv41.metal`.

How much of that interface the families actually shared (distinct `ds4_gpu_*` names called
in each family file):

| Family file | Distinct GPU calls | Named for a family (by name pattern) |
|---|---|---|
| `ds4_dsv4.c` (DeepSeek V4) | 239 | 8 |
| `ds4_glm53.c` (GLM-5.3) | 155 | 52 |
| `ds4_qwen4.c` (Qwen3.8) | 102 | 67 |
| Called by all three | 23 | |

Of the 23, most are bookkeeping (tensor alloc/read/write/view/copy, command begin/end/flush,
synchronize, the tensor-parallel gates). The compute shared by all three is about six calls:
`matmul_quant_tensor`, `matmul_f32_tensor`, `add_tensor`, `swiglu_tensor`, `indexer_topk_tensor`,
`directional_steering_project_tensor`. (DeepSeek V4's calls mostly carry no family prefix
because the engine began as V4's; many are V4-shaped all the same.)

Consequences seen that week:
- A speedup in one family reached another only when someone ported it: the M5 Ultra
  expert tiles were Qwen-only until the 2026-10-15 change, V4's packed expert path was gated to
  V4's shape until the 2026-10-15 change, the split attention was GLM's alone.
- The prefill gap to oMLX, mostly matrix multiplies, had to be closed three
  times, once per family's own path.
- Profiling meant learning three call graphs.
- A new architecture meant thousands of lines of its own kernels and wrappers
  (`ds4/docs/ADDING_A_FAMILY.md`).

## The proposal

One layer of core operations, shared by every family, each tuned once:

1. Quantized matrix multiply, one-row (decode), few-row (verify) and many-row (prefill),
   for each weight format the files use: Q8_0, Q4_K, Q5_K, Q6_K, MXFP4, IQ2_XXS, F16, BF16.
2. The routed-expert (MoE) step: gather, gate/up, activation, down, weighted sum.
3. Norms (RMS), rotary embedding, softmax.
4. Attention: dense, compressed/indexed (V4, GLM), linear/recurrent (GLM's KDA, Qwen's delta net).
5. The KV cache: store, read, quantized forms.

Families describe their layers in these operations. A family keeps a fused kernel of
its own only where a measurement shows the fusion pays, and says so in the commit.

## Layout: one folder per architecture (the first step, before any operation moves)

Done in the 2026-10-17 change: the four families' code, wrappers and own kernels moved, every
object but the source loader's function the same instruction for instruction (main's against
the move's, function by function), the golden set rerun after it.

Before it, a family's files sat in three places: its model code at the top of `ds4/`
(`ds4_glm53.c`, `ds4_qwen4.c`, `ds4_dsv4.c`, `ds4_dsv41.c`), its GPU wrappers in
`ds4_metal_glm53.m`, `ds4_metal_qwen4.m`, `ds4_metal_dsv41.m` (V4's mostly inside
`ds4_metal.m`), and its kernels among the shared ones in `metal/` (`glm53_*.metal`,
`qwen4*.metal`, `dsv4_*.metal`, `dsv41.metal`). As mlx-lm keeps one file per architecture
in `mlx_lm/models/`, ds4 keeps one folder:

```
ds4/models/glm53/   the model code, its GPU wrappers, its own kernels
ds4/models/qwen4/
ds4/models/dsv4/
ds4/models/dsv41/
ds4/core/           the shared layer: matmul, MoE, norms, rope, attention, KV cache, transport
```

A new architecture is then one new folder that calls `core/`. The move changes no
arithmetic, so the golden set must match byte for byte. It is done when nothing else is
in flight on those files (a move under someone's open edits makes every one of them a
conflict), as one landing, before the first operation moves into `core/`.

## Operation 1, the many-row matmul: done in the 2026-10-17 change

`core/matmul.metal` and `core/ds4_core_matmul.m`. The ViT encoder with f32 norms, quantized, BF16, F16 or f32
projections, 2D rotary positions, window attention by segments and a pixel-shuffle merge is the core's too
(`core/core_vit.metal`, `ds4_gpu_core_vit_encode`; Muse Spark's Perception Encoder and HY4-Flash's SigLIP2 tower
with its RMS-normed 2x2 merge run it). HY4 admits only head dimensions served by the shared vision attention
dispatch (64, 72 or 96, subject to the tower width; the shipped tower uses 72). A singleton BF16 projection
(HY4 text or shared ViT) takes the generic BF16 dispatch before encoding if the multi-matvec is disabled
or its vector loads cannot use the width and actual Metal buffer offsets. Model views start on pages,
not at the tensor: an 8-byte-aligned GGUF can still bind a BF16 weight at 8 modulo 16 in its view.
The generic dispatch uses scalar-weight, scalar-activation matvecs for inputs that cannot take vector
loads or fill a complete K tile, even past eight rows. It neither pads nor rejects those tensors.
Grouped callers still own their separate-projection fallback. Every family's prefill
projections on the tensor units go through `ds4_core_mm_encode`: the dense
Q8_0, Q4_0, Q4_K, Q5_K, Q6_K and F16 matrices of every family, GLM-5.3's BF16
ones (its vision encoders), GLM's per-head query low rank and V4's grouped
attention output (both as a batch with output strides), the K-slice rows of a
split (`ds4_gpu_matmul_quant_kslice_rows_tensor`: any type the whole takes, one
row or a chunk, the weight walked at its own row stride -- Muse Spark's attention
output under its cut by KV head). The family kernels they replace are gone (`kernel_attn_out_low_*`, GLM's
BF16 direct-RHS instantiations, the float-RHS dense ones but the one-row Q8_0
decode's).
A call whose token count is not a multiple of 32 runs its whole 32-row groups through it
and only the rest through the simdgroup kernel (the 2026-10-17 change for F16 and the K-quants;
Q8_0 always did). The one dense projection that stays outside is `kernel_qwen4_dense_mm`,
Qwen3.8's full-float path: its float activations are a precision choice the shared
matmul does not make.

What was ported from MLX, and what was measured first (2026-10-17: the kernels timed
alone, GLM's dense Q8_0 shapes, 2,048-8,192 rows, weights streamed from
memory, the engine's compile options):
- The activations go in as half. Our tensor kernels read them as float; the
  simdgroup `kernel_mul_mm` has always staged them as half, and so does MLX.
  Half alone measured 7-19% faster on the M5 Max with our own tiles. It changes the
  arithmetic (0.004% of outputs keep their bits), so it is held to the score,
  not the golden texts.
- MLX's tile layout (`quantized_nax.h` `qmm_t_nax_tgp_impl`: 64 x 64 per
  threadgroup, 32 x 32 per simdgroup in 16 x 16 fragments, weights in padded
  threadgroup memory, activations from device memory). With float activations
  it gained nothing; with half ones it measured 12-37% under the float kernel on
  the M5 Ultra at every shape, and 3-14% under MLX's own 8-bit kernel. On the
  M5 Max it lost where K is two to four times the outputs, which keeps the
  direct-RHS kernel there. The two compute the same values bit for bit
  (`make test-core-mm`), so the choice is speed only.
- Through the app (the Studio alone, the speculative prefill off, a warm second prompt, 2026-10-17) the
  half activations on these tiles made every family's 8K and 32K prefill faster, the long-fixture scores
  inside the gate's bar, and the golden set was recorded anew: the texts moved, as a change of arithmetic
  moves them. So did the ragged prefix (a call's whole 32-row groups on the core, the rest on the simdgroup
  kernel; the same conditions, 2026-10-17: GLM-5.3 Flash 8K 5.80 -> 5.40 s, Qwen3.8 8K 3.13 -> 2.97 s, the rest level, the scores inside the bar and moving both ways).
- What was left in the prefill after the matmuls reached MLX's rates (Qwen3.8 at 8K, 2026-10-17) was the
  elementwise passes, each running at the memory's rate (each counted from its shapes over its median time):
  bytes, so fewer passes over the float rows, or rows stored narrower.
- GLM-5.3's BF16 text projections (the indexer's q_b, the KDA's low-rank pairs, the pool
  gate) ran a text prefill on the simdgroup kernel; only the vision encoders took the core.
  The 2026-10-17 change let text rows take it too (`DS4_GLM53_BF16_CORE`), which measured faster at 8K
  and 32K with the long fixture no worse, and made it the default (`=0` keeps the simdgroup kernel).
- Not kept: a Q8_0 prefill's 2-16 tail rows on the multi-token matvec instead of a
  32-row simdgroup tile (2026-10-17, opt-in). The timeline had charged GLM-5.3's
  eight-row tails a share of an 8K prefill; through the app (two rounds each, warm, every
  family at 8K and 32K) it was within the runs' spread, so it was removed.
- The pair (2026-10-17). Three faults were behind the GLM-5.3 Flash Q4 pair's prefill: the kept balance was
  full of experiment copies and dropped every new model's runs; a speculative run reported its balance every
  256 passes, which GLM-5.3's chain never reached in a 256-token answer; and a tensor world's GLM ranks ran
  the routed prefill on the grouped simdgroup kernels, because the tensor units' tiles had bound the whole
  expert tensor a rank does not map (on the pair: 972 ms of a 1K prefill's experts against 329 alone). The
  2026-10-17 change gives the tiles the rank's window, as Qwen3.8's have, and made it the default: the pair's
  Q4 8K prefill went from 10.70 / 9.56 to 7.42 / 7.40 s, the long fixture 0.66200 -> 0.65905, three ranks'
  chain text one token a step's. A tensor world's GLM-5.3 prefill attention falls back off the
  tensor units when a rank's heads are not a multiple of 16 (44 of 64 at the dense table 44,20), and the
  world adds conversions and the exchange (two reduce gates a layer).
- After those, with the shares pinned, the pair's prefill was bound by each rank's own kernels, not by the
  link (2026-10-17): both ranks took 22-29 us a row a layer between gates, balanced, where the Studio alone
  took 12.9 for the whole of the work. A 1K prefill's timeline at the leader's full share showed where: half
  conversions, the SwiGLU unfused, matvecs for eight-row pieces, the attention on its simdgroup kernel. The
  encoder timeline is not safe on a tensor run of that size: its sample buffers ran out and the world failed.
  Not kept, measured on the pair (2026-10-17): the prefill heads in sixteens (48,16, so both ranks take the
  causal attention on the tensor units) -- 8K 5.99 / 6.02 against 6.05 / 6.05, 32K 25.0 / 25.2 against
  25.9 / 25.1 pinned -- and the dense table in sixteens for decode too cost 10-20% of decode; GLM-5.3's rows
  split (DS4_GLM_TP_ROW_SPLIT=1) -- 8K 7.97 / 7.96 against 6.09, 32K 32.5 / 31.9 against 25.1, the long
  fixture 0.66900 against 0.66000. And the planner did not hold still: launch to launch at the same prompts
  its splits moved over experts 189-216 of 288, prefill 192-218, dense 43-48 of 64, and the 8K prefill with
  them by ~15%.
- The half copy is one conversion pass per call (measured on the M5 Max, 2026-10-17: ~0.55 TB/s,
  0.08-0.73 ms at 2,048-4,096 rows); each matmul's gain was larger than its
  copy at every shape. The 2026-10-17 change makes one copy serve the
  projections that read the same rows: `ds4_gpu_core_mm_same_input` brackets
  them, and inside a bracket a matmul whose rows are the last one's (buffer,
  offset, span, command buffer) skips its conversion -- Qwen3.8's qkv and
  gate, its q, k, v and indexer projections, its shared expert's gate and up;
  GLM-5.3's KDA Q, K and V, its shared expert's and dense FFN's gate and up;
  V4's q_a and kv and shared gate and up; V4.1's shared gate and up. Qwen3.8 at
  8K had converted 4.75 times a layer where two inputs are distinct. The halves are the same pass's,
  so every output keeps its bits (`make test-core-mm` (9)); through the app every family's prefill
  measured faster and the golden set was equal in every file.
- A producer can write the half rows itself. The 2026-10-17 change has Qwen3.8's
  hyper-connection norm and mix write their outputs as half beside the floats
  -- `(half)v` of the float they store, so the bits are the conversion's
  (`make test-qwen4-kernels`: both norm kernels and the mix, 40 and 300 rows)
  -- and `ds4_gpu_core_mm_rows_have_half` opens a bracket over those copies:
  the HC down projection reads xn's halves, and qkv and gate, q/k/v and the
  indexer's, the shared expert's gate and up and the routed experts' gather
  read mixed's (`ds4_core_mm_half_rows_of`), on one machine's prefill rows (a
  tensor world exchanges rows into mixed after the mix, so it converts).
  `make test-core-mm` (10) holds a registered copy to the conversion's bits and
  proves the matmul reads it.
- Qwen3.8's gated norm (`kernel_qwen4_gdn_out`) writes its rows as half the same way for the delta-net
  out projection (`ssm_out`, Q8_0, 6,144 wide, 36 layers): on one machine's prefill past 32 rows it stores
  only the half below `ds4_gpu_matmul_half_rows` (the rows the core's matmul reads as halves: none without
  the tensor units or under `--quality`) and the float from there, which the tail of a row count off the
  32-row grid reads, so the conversion pass and the float store of those rows go (2026-10-31). The bits are
  the conversion's (`make test-qwen4-kernels`: 33, 64, 200, 2,048 and 2,049 rows, the projection on the
  halves against the projection on the floats). `DS4_QWEN4_OUT_HALF=0` converts the floats again; the
  engine's line `the gated norm writes the out projection's half rows` says the path ran. The HC norm's
  float-skipping split is the same function's.
- HY4-Flash's whole-row NAX attention writes FP32 latent heads. For prefill
  chunks that take the staged per-head `v_b` matmul, `ds4_gpu_core_head_mm_rows_tensor`
  converts those activations to half before the pinned tile multiply. The input
  retains its row stride and head offset for tensor-parallel cuts.
- In GLM-5.3's prefill, a chunk's dense prefix (its first 2,048 rows from position 0,
  where every key is visible) ran the flash kernel,
  `kernel_flash_attn_ext_f16_dk512_dv512`, well under the tensor-unit kernel's rate on the rows after it.
  The 2026-10-17 change sends it to the causal tensor-unit kernel wherever
  that kernel runs (`ds4_gpu_glm_attention_causal_on_tensor_units`); it measured faster at 8K and 32K with
  the long fixture inside its bar. `DS4_METAL_DISABLE_GLM_ATTN_NAX=1` keeps the flash kernel.
- DeepSeek V4's and V4.1's prefill indexed attention (the window plus 512 selected compressed rows, head dim
  512) can run on the tensor units from sixteen rows (`kernel_core_indexed_mixed_attention_nax`: a token's
  sixteen heads a threadgroup, 128 slots a tile, P into P V as two halves). It is a new reduction order, not
  exact, and it runs by default since its score landed (2.2: V4.1's six official sets 0.33% better, V4's
  unchanged; `DS4_METAL_V4_ATTN_NAX=0` turns it off); off, the heads16 dual kernel runs, which computes heads8's
  bits and runs without the tensor API too (`DS4_METAL_DISABLE_ATTN_DUAL_M3=1` keeps heads8 there).
- The core takes F32 matrices too (`kernel_core_mm_tile_f32`: each value
  rounded to half as the tile stages it, as F16 and BF16 are;
  `ds4_gpu_matmul_f32_rows_core_tensor`, `make test-core-mm` (11)). Qwen3.8's
  router (`ffn_gate_inp`, 2,560 -> 512, F32) ran on the float simdgroup kernel
  `kernel_qwen4_dense_mm`. The 2026-10-17 change sends a prefill's router rows past 32 through the core, the
  mix's half rows as its input. Measured on the Studio alone (2026-10-17, warm, two rounds):
  8K 2.316 / 2.214 -> 2.171 / 2.170 s, 32K 8.77 / 8.72 -> 8.56 / 8.52; the long
  fixture 0.12487 -> 0.12462 nats a token. So it is the
  default (`DS4_QWEN4_F32_CORE=0` keeps the float kernel); the routing's
  rounding moves, so Qwen3.8's golden texts were recorded anew.
- HC pre's 24-wide projection (GLM-5.3's BF16 `hc_attn_fn` / `hc_ffn_fn`,
  DeepSeek V4's and V4.1's F16) ran as the plain RMS norm, which writes the
  normalized 4 x 4096 row out and back, and a 32-row matmul whose 24 outputs
  fill one 64-wide tile with all of K=16384 in each threadgroup: 31
  threadgroups for a 968-row chunk on an 80-core GPU. The 2026-10-18 change
  adds `ds4_gpu_hc_rms_project_rows_tensor` (`metal/dsv4_hc.metal`): 32 rows
  and one slice of K a threadgroup, x read once with its squares summed while
  it is staged, float simdgroup matrices, and a second kernel that adds the
  slices and applies 1/rms; K is cut by the shape alone, so a pair's ranks get
  the same bits. One call on the M5 Max (2026-10-18): 4,096 rows 1,878 -> 543 us, 3,400
  1,711 -> 442, 968 673 -> 132; against fp64 the error fell from 7.6e-6 to
  6e-8 of the summed magnitudes. `make test-hc-project-rows`. Through the app
  (the Studio alone, 2026-10-18, warm, two rounds each way): GLM-5.3 Q4 8K 4.335 / 4.342
  -> 4.217 / 4.209 s, 32K 19.17 / 19.19 -> 18.67 / 18.66; DeepSeek V4 8K 6.284
  / 6.283 -> 6.143, 32K 26.65 / 26.63 -> 26.08; the long fixtures 0.66302 ->
  0.67336 (anchor 0.66239) and 0.32974 -> 0.33119 (anchor 0.32777), GLM's step
  in a handful of tokens (308 worse, 305 better, the ten largest 85% of it).
  The default since the 2026-10-18 change (`DS4_HC_PROJECT_ROWS=0` keeps the norm and
  the matmul); V4.1's 20480-wide F16 fn takes it too.
  Qwen3.8 has no such projection: its HC is a weighted norm into low-rank down
  and up projections, which already run on the core from the norm's half copy.
- GLM-5.3's BF16 text projections left on the simdgroup kernel after that:
  the prefill router (its F32 matrix converted once a layer into a BF16 slab),
  slow because 288 outputs are not
  whole 64-wide tiles; and, in the chunk a prompt ends on, every narrow
  projection's whole call (KDA f_a, beta, g_a, the indexer's attn_k and
  pool_gate), since the rows after the last 32-row group had nowhere else to
  go. The 2026-10-18 change sends those rows through the core's tail and pads
  the router's slab to 320 rows (the added rows written as zeros), its logits
  compacted back to 288 (`make test-glm53-bf16-mm` runs a third time for it).
  Measured on the Studio alone (2026-10-18, two rounds each way): 8K 4.316 / 4.314 ->
  4.321 / 4.309 s, 32K 19.063 / 19.063 -> 19.004 / 18.989, the long fixture
  0.66302 -> 0.66735 (anchor 0.66239): level at 8K, a third of a percent at
  32K, so it is the default (`DS4_GLM53_BF16_NARROW_CORE=0` leaves
  those rows to the simdgroup kernel).
  The same landing has GLM-5.3's prefill norms write their rows as half beside
  the floats (`kernel_rms_norm_mul_f32_4_h`, `make test-norm-half`), so the
  projections on those rows read that copy through
  `ds4_gpu_core_mm_rows_have_half` instead of converting the rows again: the
  attention norm fed four conversions a KDA layer (q/k/v, f_a, beta, g_a) and
  four a DSA layer (q_a, the indexer's k and gate, kv_a), the FFN norm one for
  each of the router, the shared expert, the dense FFN and the routed experts.
  The same halves bit for bit. The DSA layer's brackets stood only in the
  batch path that indexed prefill had replaced, so every prefill chunk still
  converted the attention norm before q_a, the indexer's k and gate, kv_a and
  the indexer's weights projection; the indexed path brackets them too
  (`DS4_GLM53_DISABLE_DSA_NORM_HALF=1` converts again, the same bits).
  Inside the BF16 store bracket the same call runs
  `kernel_rms_norm_mul_f32_4_rbf16_h`, which rounds the float before both
  stores, so the half is (half) of the rounded float: V4.1's attention and
  q_a norms take it for q_a, kv and q_b (`test_deepseek41_metal --norm-half`).
- The staged tile (`kernel_core_mm_staged_*`, 2026-10-31). The tile kernel
  staged one weight tile and crossed two barriers a K step, so each
  simdgroup waited on the device read of the next tile; it took only whole
  64-row groups, so a count off a 32-row group ran its 32-row groups and
  then a padded 32-row tail, two passes over the matrix (from 192 rows),
  and the simdgroup kernel below that. The staged tile keeps the tile's 64 x
  64 output tile, its 16 x 32 x 16 products and its k order, so the same
  bits; each simdgroup takes 16 tokens over all 64 outputs, the weight tile
  is held twice in threadgroup memory (the next step's blocks read into
  registers before this step's products and dequantized into the other copy
  after them), the next step's activations are read ahead, one barrier a
  step, and its stores stop at the token count, so a projection's rows go in
  one dispatch (`ds4_core_mm_encode_rows`: from 192 rows, from 32 for
  GLM-5.3's narrow BF16 and its router logits, which sent every tail through
  the core). Timed alone (synthetic weights streamed from memory, each
  family's dense shapes, count x time a forward pass, Q8_0): on the M5 Ultra
  1.21-1.71x at 32-256 rows, 1.91-2.68x at 300 and 570, 1.12-1.23x at 512,
  0.98-1.13x at 1,024-4,096; on the M5 Max 1.01-1.77x at 32-256 rows,
  1.26-1.65x at 300 and 570, 0.97-1.10x at 512 and 0.83-1.03x from 1,024: two
  machines want different kernels at the same shape, so which one runs is
  measured on the machine, not read off its name. At load, once the model's
  views are warm, the engine times the three kernels on the loaded model's own
  dense (format, K, N) at 512, 1,024, 2,048 and 8,192 rows
  (`ds4/core/ds4_core_tune.m`): one command buffer a pass, the GPU's own start
  and end times, the fastest of two passes after a warm-up, smallest rows
  first, and a larger bucket skipped once the time already spent on that shape
  says it will not fit the 2.5-second budget the load allows it. The staged
  tile keeps a shape unless another kernel is 10% faster on it, and it keeps
  it too when two runs of it differ by more than 3%. The pick is keyed by the
  GPU's feature vector (its family support bits, threadgroup memory and
  recommended working set), the macOS build and the engine build, never the
  marketing name, and kept in `~/.jucee/kernel-tune.ini` through a temporary
  file and a rename, so every Mac in a cluster keeps its own; the next load of
  the same engine and GPU reads that file instead of timing again. Where no
  pick is recorded the fit rules decide (the staged tile where it fits, else
  the tile, else the direct-RHS kernel), so a load never changes a kernel on
  its own. A pick that moves a shape from the tile to the staged tile can
  move that machine's sums, because the staged tile cuts K where the grid has
  few tiles (below) and the tile never does: the M5 Max took the tile from
  1,024 rows before its picks were measured and takes the staged tile on all
  43 shapes in its record since, which moved the pair's long-path scores by
  0.2-1.2% and its official sets by +0.03 to +0.24%, each set inside two paired
  standard errors (2026-11-09); the M5 Ultra's picks kept the staged tile it already
  ran, and its scores did not move. Through the app, the Studio alone, each family's prefill:
  GLM-5.3 Flash 1.08-1.28x at 47-1,905 rows, 1.035x at 8K, 1.026x at 32K;
  Qwen3.8 1.25-1.47x at 322-1,955 rows, 1.18x at 8K, 1.046x at 32K;
  DeepSeek V4 1.19-1.20x at 321-613 rows, 1.046x at 8K, 1.015x at 32K;
  V4.1 Q2 1.06x at 321-613 rows, 1.024x at 8K, 1.012x at 32K; level where
  the rows still take the simdgroup kernel. Every layer's hash equal with
  the old kernels forced (`DS4_CORE_MM_KERNEL=tile`), each family alone, and
  `make test-core-mm` (1), (12), (13). The host gives the staged tile a shape only where the outputs and K
  are multiples of 64 and every half activation row is 8-byte aligned, the buffer offset too (its 4-wide
  reads). Two defaults alter output, both on since
  the commit that scored them together: K is cut in two or four where the grid
  has few tiles (`DS4_CORE_MM_SPLITK=0` keeps it whole), and 17-191 rows off a
  32-row group take the staged tile instead of the simdgroup kernel
  (`DS4_CORE_MM_STAGED_SMALL=0` gives them back). Together,
  through the app on prompts under 200 rows, they give 1.13-1.60x the old
  kernels' rate (GLM-5.3 Flash 1.27-1.45x, Qwen3.8 1.28-1.60x, V4
  1.26-1.34x, V4.1 1.13-1.17x), where the staged tile alone gives GLM-5.3
  Flash 1.08-1.14x and the others 0.99-1.02x.
  A two-by-two variant (four simdgroups of 32 tokens x 64 columns, a 64 x 128 tile, K staged 32 at a time
  in two buffers, Morton walk; the staged tile's bits) was tried and not kept: the M5 Max's load-time tuner
  (2026-11-22) timed it 3.5-4x the staged tile at every HY4 shape, e.g. 16,384 -> 3,072 at 2,048 rows
  16,161 us against 4,310, 1,024 -> 16,384 4,710 against 1,300.
- A row's bits and the row count (2026-10-31). A caller that runs a matmul on
  fewer rows than it would have (V4.1's Engram projection on a chunk's unique
  tuples) must get each row's bits as the full count gives them. With nine or
  more rows the F16 call has two classes. The tensor kernels (tile,
  direct-RHS, staged and the padded tail) take a count that is a multiple of
  32, or 192 and up (`ds4_gpu_matmul_core_rows`); `make test-core-mm` requires
  them equal bit for bit at 6144->25600 over 32-8,192 rows in any order. Every
  other count of nine or more (9-31, and 33-191 off a multiple of 32), and every
  count without tensor units or in quality mode, runs the simdgroup kernel,
  which rounds differently from the tensor kernels; the same test requires a
  row's bits from it equal at any count of it below its class. Under nine rows
  the matvecs take over.
  `ds4_gpu_matmul_f16_tensor_class(..., n_tok, class_rows)` runs `n_tok` rows
  in the class of `class_rows`: for a tensor-kernel class, rows under 32
  through the padded tail and any other count as a multiple of 32 plus the
  tail, never the simdgroup kernel; for a simdgroup class, the simdgroup
  kernel even at a multiple of 32. It refuses where it cannot:
  `ds4_gpu_matmul_f16_class_holds` is false for a class of eight rows or fewer
  and whenever a row's kernel or its K split depends on its place: a forced
  `DS4_CORE_MM_KERNEL`, `DS4_CORE_MM_TAIL=0`, and the K split and the small
  staged rows, which are on by default, so the class holds only with
  `DS4_CORE_MM_SPLITK=0` and `DS4_CORE_MM_STAGED_SMALL=0`. `make test-core-mm` checks rows of tensor-kernel classes (200,
  1,023, 4,096, 8,192) against the 8,192-row call and rows of simdgroup
  classes (9, 31, 33, 40, 191) against their own call.
- What the matmuls are not: MLX's own kernels timed alone on the Studio (2026-10-17) at
  Qwen3.8's prefill shapes (7,872 rows, no model loaded) ran qkv in 3.86 ms at
  4 bits (ours, Q8_0: 3.96), q in 4.56 (4.72), the hyper-connection's down and
  up in 0.89 and 0.66 (ours, F16: 0.72 and 0.53); 4 bits gained MLX about 5%
  over its 8. Its routed experts at Qwen3.8's shape took 11.68 ms a layer at
  8,192 rows, ours 12.25 over 7,882 in two chunks. So on 2026-10-17 the time left against oMLX was in the work around the matmuls, which oMLX also does in its own way, and our share of it was a ceiling on that gap, not its size.

## The routed-expert step's prefill path: moved in the 2026-10-18 change

Everything Qwen3.8 and GLM-5.3 both run between the router and the residual, moved out of
`models/qwen4/` with no arithmetic change and renamed: each expert's row lists, the gather into
expert order, the engine's gate/up and down tiles (simdgroup and tensor-op), oMLX dev2's tiles
(`core/core_moe_routed.metal`, a library of its own), the tensor-parallel owner mask and expert
window, and the reduce (`core/core_moe.metal`, `core/ds4_core_moe.m`; the bind and dispatch
plumbing under it in `core/ds4_core_dispatch.m`). GLM-5.3 had been calling all of it from Qwen3.8's
folder since the 2026-10-15 change. The calls are `ds4_gpu_core_moe_*`; the kernels `kernel_core_moe_*`. The
switches keep their names (`DS4_QWEN4_MOE_*`), so every measurement already written still reads.
Checked by the routed and tensor-tile kernel tests, GLM's routed-tile test and the golden set,
every file the same.

Not in that move: each family's decode expert kernels, which are one operation over different weight
formats (item 6 under "What is left": Qwen3.8's and GLM-5.3's moved into the core unchanged after it,
`core/core_moe_mv.metal` and `core/core_moe_pair.metal`; V4's are the shared `kernel_mul_mv_id_*` in
`core/core_moe_vec.metal`); and DeepSeek V4/V4.1's prefill experts, which ran the expert matrix kernels rather than these tiles then (item 5: they take the tiles by default since 2026-10-18, on one machine or a pipeline stage). Each family onto the shared kernel is a landing of its own that carries
its score.

## The layer (2026-10-18)

Measured two ways before the moves: the call graph from each family's model file to the kernels it can reach, and
the kernels each family really dispatched in an encoder timeline of an 8K prompt and 64 decode tokens, every family
in every mode it ships in (alone, the pair, the pipelines). 301 kernels ran, 71 of them in two or more families,
and all but the matmul's were outside `ds4/core/`. Now each operation is one set of files in `ds4/core/`:
`core_<op>.metal` for its kernels, `ds4_core_<op>.m` for the wrappers that encode them, and
`ds4_core_<op>_pipelines.m` for its pipelines, created by `ds4_core_<op>_pipelines_init` (which also refuses when a
required one is missing) and released by its cleanup, both called from `ds4_gpu_init` and `ds4_gpu_cleanup`:

| Operation | Kernels | Host |
|---|---|---|
| many-row matmul | `matmul.metal` | `ds4_core_matmul.m` |
| one-row and few-row matmuls, the quantized and attention-output projections; the fused one-row multi-projection (q_a, kv and the compressor) and the shared expert's split gate/up and down | `core_matvec.metal` (the dense K-format forms in `core_moe_vec.metal`) | `ds4_core_matvec.m` |
| two Q8_0 projections of the same two to eight rows in one dispatch (Qwen3.8's qkv and gate; V4.1's q_a and kv in its verify rows and its drafter's layer, the `_rbf16` instantiation, fuse name `qkv`; GLM-5.3 Flash's q_a and kv in its verify rows, unrounded): each threadgroup runs the multi-token matvec's own implementation on one of the two matrices, so the bits are the two separate calls', and the rounded form and GLM-5.3's entry decline wherever the separate call would run another kernel | `core_rows.metal` (`kernel_core_q8_concat_tok<R>`, `_rbf16`) | `ds4_core_matvec.m` (`ds4_gpu_matmul_q8_0_concat_rows`, entered from `ds4_gpu_qwen4_q8_pair_tensor`, `ds4_gpu_matmul_q8_0_pair_rbf16_tensor` and `ds4_gpu_matmul_q8_0_pair_rows_tensor`) |
| the routed-expert step: router (with the fused projection-and-select and the router with the shared gate/up), decode experts, prefill tiles, reduce | `core_moe.metal`, `core_moe_vec.metal`, `core_moe_mv.metal`, `core_moe_pair.metal`, `core_moe_routed.metal` | `ds4_core_moe.m`, `_pipelines.m`, `ds4_core_moe_pair.m`, `_pipelines.m`, `ds4_core_dispatch.m` |
| the shared expert's gate, up and SwiGLU of two to eight verify rows in one dispatch, with their three roundings (V4.1, fuse name `rmid`): the one-row router-and-mid kernel's shared cohorts with a sum a row, so the bits are the two rounded matvecs and the rounded SwiGLU's; it declines wherever a separate call would run another kernel. The rows' router and select stay two dispatches: the select runs a threadgroup a row, and inside the router's dispatch only its last threadgroup can select (a threadgroup cannot wait for another without spinning), one row after another, which was timed slower at every row count (2026-11-09) and removed. And the shared down with its add inside the routed rows' two dispatches (fuse name `spair`, Q2_K down, after the one-dispatch mid): the pair's extra slices run the multi-token Q8_0 matvec's own implementation with its rounded store, and the slot sum adds each row's shared row | `core_matvec.metal` (`ds4_core_shared_mid_cohorts_tok`, `kernel_core_shared_mid_swiglu_q8_0_tok<R>_rbf16`), `core_moe_vec.metal` (`kernel_mul_mv_id_iq2_xxs_pair_swiglu_pack2_hgrid_shared_q8_0_tok<R>_f32`, `kernel_mul_mv_id_q2_K_slot_sum_f32`) | `ds4_core_matvec.m` (`ds4_gpu_shared_mid_swiglu_q8_0_rbf16_rows_tensor`), `ds4_core_moe.m` (`ds4_gpu_routed_moe_shared_down_q8_0_rows_next` before `ds4_gpu_routed_moe_rows_tensor`) |
| one to eight rows' routed down with their slot sums and hyper-connection adds in one dispatch (Qwen3.8's `qwen4_graph_moe` at one to eight rows on one machine or a pipeline stage with the shared expert as slot eleven; `DS4_QWEN4_DOWN_REDUCE=0` runs the two dispatches at one row, `DS4_QWEN4_DOWN_REDUCE_ROWS=0` at two to eight; it reaches every call of that function of up to eight rows there: the decode step, the MTP drafter's steps, a verify window's rows and the session batches): the grid is (rows, row groups), the row fastest, so a weight row's threadgroups for every row are launched side by side; a threadgroup takes a few output rows of every slot of one row (on the specialized pipeline two at one to three rows and four at four to eight, `DS4_QWEN4_DOWN_REDUCE_NR=1..4` to ask for another count; at one row with that switch unset, `DS4_QWEN4_MOE_MV_NR` when it is set, as the one-row down took it before the one-dispatch form, so a run that set it keeps its count, and two when neither is set; two on the generic one), a simdgroup a slot running the MXFP4 prefetch down's row loop with its lanes and `fp` pragmas over all its output rows at once, the activations loaded once a block for them (`core_moe_mv_down_mxfp4_pf_rows`; under `contract(off)` and `reassociate(off)` each output row's statements are the prefetch down's, in its order), the shared slot its same `core_row_dot`, writing `part` as the down does and the slot's value to threadgroup memory; one barrier; then one lane an output row sums the slots in slot order, adds the shared expert by its row's gate and adds into the row's R in place with `kernel_core_moe_reduce`'s statements, the row's hyper-connection weights from its own inject partials, writing `blk` as the reduce does. It declines before encoding, and the down and reduce dispatches run, wherever the down would not be the prefetch kernel, without a shared slot, past eight rows, with a 16-bit residual, or where its pipeline (specialized or generic, the one the call would take) cannot hold a simdgroup a slot; a tensor rank never asks for it (its reduce is the owned-slot reduce into the rank's partial, with no hyper-connection add before the exchange). `ds4: Qwen3.8 one-row routed experts run ...` and `ds4: Qwen3.8 rows: routed experts run ...` say the path ran (`... the one-dispatch form declined ...` that it declined); the kernel test holds `part`, `blk` and R to the two dispatches word for word at one to eight rows, at every rows-a-threadgroup count and the default (`check_down_reduce`). One row is the default because the one-row step measured shorter with it and the delta-net dispatch below (the Studio alone, 2026-11-15, drafter off, 8K prompts, three trials: 76.7-76.9 t/s against 74.3-74.6, texts equal). The rows-a-threadgroup counts and two to eight rows are the defaults from `QWEN4_EXPERT_ROWS_TIME=1` (the Studio alone, 2026-11-15, job log `qexp-time-1115-194259`, us a call a layer, the down and the reduce against one dispatch at one / two / four rows a threadgroup): 1 row 34.2 against 30.9 / 28.4 / 30.2; 2 rows 44.8 against 47.4 / 40.5 / 41.3; 3 rows 58.3 against 64.5 / 53.0 / 53.4; 4 rows 71.0 against 82.8 / 66.2 / 63.7; 6 rows 96.4 against 116.8 / 90.9 / 83.8; 8 rows 122.5 against 151.4 / 116.3 / 103.9. V4.1, GLM-5.3 Flash and V4 run their own routed kernels and never call the MXFP4 prefetch down; Muse Spark calls `ds4_gpu_core_moe_mv_down_tensor` with IQ2_XXS experts and no shared slot, so it does not apply there | `core_moe_mv.metal` (`kernel_core_moe_mv_down_mxfp4_pf_reduce`, the row loop `core_moe_mv_down_mxfp4_pf_rows`) | `ds4_core_moe.m` (`ds4_gpu_core_moe_mv_down_reduce_tensor`, `core_moe_mv_reduce_rows`) |
| attention: flash attention, indexed and mixed attention, masks, steering | `core_flash_attn.metal`, `core_attention.metal` | `ds4_core_attention.m`, `_pipelines.m` |
| the sparse-attention indexer's scores | `core_attention.metal` | `ds4_core_indexer.m` |
| norms; the rotary tail and a model's own rope table; the per-head norm with the rope tail | `core_norm.metal`, `core_rope.metal` | `ds4_core_norm.m`, `ds4_core_rope.m`, `_pipelines.m` |
| hyper-connections, and the fused decode seam (norm and mix with the split and pre norm, after an expand or not), output b with its expand, the shared down with its expand, the head's stream weights | `core_hc.metal` | `ds4_core_hc.m`, `_pipelines.m` |
| elementwise and data movement, quantize to BF16/FP8/FP4 | `core_bin`, `core_glu`, `core_cpy`, `core_get_rows`, `core_set_rows`, `core_repeat`, `core_concat`, `core_sum_rows`, `core_unary`, `core_argsort`, `core_softmax`, `core_rows.metal` | `ds4_core_elementwise.m`, `_pipelines.m`, `ds4_core_rows.m` |
| the bf16 matmul; two BF16 projections of the same two to eight rows in one dispatch (`kernel_core_mul_mv_bf16_f32_splitk_pair_t<R>`: the split-K rows kernel's statements, the matrix and the output taken from the grid's second coordinate); one row's BF16 matvec over up to three matrices in one dispatch, the matrix from the grid (`kernel_core_mul_mv_bf16_f32_splitk_multi3` and `_wide_multi3`, GLM-5.3's KDA small projections and indexer key and gate; `kernel_core_mul_mv_bf16_f32_qkv`, its KDA q, k and v on the M3 Ultra); the decode rows forms of each one-row BF16 matvec, its body moved into a function the one-row kernel calls and a rows kernel calls with the row from the grid's fastest axis (`_splitk_rows`, `_wide_rows`, `_row_rows`, `_splitk_multi3_rows`, `_wide_multi3_rows`, `_qkv_rows`), so a session batch's row is the one-row call's bits by construction | `core_bf16.metal` | `ds4_core_bf16.m` (`ds4_gpu_core_matmul_bf16_pair_rows`, `ds4_gpu_core_matmul_bf16_multi_decode_tensor`, `ds4_gpu_core_matmul_bf16_qkv`, `ds4_gpu_core_matmul_bf16_decode_rows_tensor`, `ds4_gpu_core_matmul_bf16_multi_rows_tensor`, `ds4_gpu_core_matmul_bf16_qkv_rows`) |
| the vision encoders' shared steps; DeepSeek's vision tower (V4 and V4.1) | `core_vision.metal`, `core_dsvision.metal` | `ds4_core_vision.m`, `ds4_core_dsvision.m` |
| in-place F32 row bias from mapped weights (HY4-Flash Engram KV, the ViT patch and final projector, and Qwen3.8's final vision projector); not the BF16, fused residual, or fused GELU operations | `core_vit.metal` (`kernel_core_vit_bias_act`, bias-only mode) | `ds4_core_vit.m` (`ds4_gpu_core_add_row_bias_f32_tensor`) |
| tensor-parallel gates, single-slot copies, keep-alive (the tensor world's and the pipeline's: on the engine's queue, only while a stage waits), slot mask, bandwidth probe | `core_attention.metal` (`kernel_core_tp_*`) | `ds4_core_tp.m` |

Under tensor parallelism the routed-expert reduce skips a slot this rank does not own by its id
(`selected[...] < 0`, the `owned_only` path of `kernel_core_moe_reduce` in `core/core_moe.metal`), never by
giving the slot a weight of 0. A masked slot's `part` rows are not rewritten, so they hold whatever an earlier
dispatch left there, and 0 x NaN is NaN; the NaN surfaces in the logits several layers later, not at the masked
layer. Any new reduce or prefill list builder that serves a split world skips by id too, and its kernel test
fills `part` with NaN first (the Qwen3.8 tensor plan's failure mode F2, written down before its code).

The packed prefill pass (`ds4_gpu_routed_moe_batch_tensor`, 512 to 8,192 rows, the tensor-core matrix kernels)
follows the same rule in a split world: its list builder (`kernel_mul_mm_id_map0`, given the rank's range) lists
no expert the rank does not own, so the pack, gate, up and down kernels see only owned pairs; the activation
(`kernel_core_moe_swiglu_weight_f16_owned`) returns on an unowned pair and the sum
(`kernel_core_moe_sum6_f32_owned`) adds a row's six slots in slot order with +0 for a slot it does not own, the
add the zero-filled pass made. `gate`, `up`, `mid` and the down rows of unowned pairs are not written and hold
whatever was there; only `out` is whole. Before this a rank wrote zeros for every pair it did not own and ran the
activation and the sum over them: on a pair of ranks the M5 Max, holding 34 to 53 of V4.1's 384 experts, spent
22.4-23.6 ms a layer in the pass over 5,900-6,300 of the other rank's rows whatever it held (2026-11-09). With it
that pass took 19.39 ms against 23.52 over 5,632 rows at 53 experts, and its own 2,560 rows 11.20 against 12.87;
the M5 Ultra at 331 experts 46.84 against 47.48 and 24.51 against 25.06, no stage slower (the stage profile,
2026-11-10). A pair's prefill did not move with it, 3,136 t/s against 3,176 at 32K alternated at one pinned split:
there the M5 Ultra paces the layer and the M5 Max waits the time it gains at the partial gate, so the pass is kept
for the work it drops, not for a rate.
`DS4_METAL_DISABLE_ROUTED_OWNED_PAIRS=1` puts the zero-filled pass back, and a graph dump
(`DS4_METAL_GRAPH_DUMP_PREFIX`) takes it, because it writes every pair's rows out. A rank says once that its pass
runs its own pairs alone. DeepSeek V4.1 (IQ2_XXS / Q2_K at any world, MXFP4 at two ranks) and DeepSeek V4's MXFP4
pair reach it; DeepSeek V4's Q2 experts run the expert-grouped tiles, GLM-5.3 routes eight experts a row and
Qwen3.8 and Muse Spark run their own matrix paths, which already list by owner.

A family's folder holds what only it runs: `models/<f>/*.metal`, `ds4_metal_<f>.m` and, for GLM-5.3 and V4,
`ds4_metal_<f>_pipelines.m`. `ds4_metal.m` keeps the runtime: the device, queue and library, tensors and command
buffers, model views and residency, the expert streaming cache, timelines and tapes, the pipeline cache;
`ds4_gpu_init` creates no pipeline itself. `ds4.c` calls no family's GPU function by
name: GLM-5.3's vision encoder is reached through the family table (`load.vision_encode`).

The host side of an image prompt is shared in `ds4.c` beside `ds4_prompt_append_vision`.
`ds4_chat_append_vision_turn` builds a user or tool message with images between the family's turn markers
(`chat.vision_turn_open` / `chat.vision_turn_close`: Qwen3.8 and HY4-Flash; `chat.vision_turn_text`: HY4-Flash's
marker escaping). `ds4_vision_span_at` finds the image a
position belongs to (DeepSeek V4.1's image rows, router bias, Engram skip and row batching; Qwen3.8's image rows;
HY4-Flash's Engram skip and positions). `ds4_vision_mrope_pos` gives a position its three M-RoPE coordinates from the
image's token grid and carries the image's offset (Qwen3.8's prefill, decode, round, rows form and reference;
HY4-Flash's prefill and its key pools). `ds4_vision_place_rows` writes a chunk's image rows over its token
embeddings, each row RMS-rescaled when the family asks (Muse Spark rescales into its normed stream; HY4-Flash
writes them as they are, before its stream broadcast). `ds4_vision_bind_tensor` checks a tower
tensor's F32 vector or packed matrix layout before handing off a mapped offset.
`ds4_vision_bind_vit_layer` uses it to bind one block's sixteen norms, projections and biases
into `ds4_gpu_core_vit_layer` (Muse Spark's Perception Encoder and HY4-Flash's SigLIP2 tower).

How it got there, one operation a commit, each checked against its parent: every engine object compared function
by function in the disassembly, `ds4_metal.m`'s LLVM IR function by function with every global named by its
contents (a move changes neither; where a commit changed code the message names the functions), the kernels
`ds4_gpu_init` creates listed before and after, and the `make test-*` targets the files reach. The Metal moves
renamed family-named kernels and helpers to core names where a shared wrapper reaches them by shape or setting
(V4's router, its SwiGLU weight and expert sum, its packed attention reduce, the indexer's FP4 rounding, GLM-5.3's
TP-flagged matvec, Qwen3.8's paired Q8_0 matvec, V4.1's quantize, GLM-5.3's grouped indexer scores and bf16
matmul, DeepSeek's vision tower). Unused code went with it: six pipelines nothing dispatched and their kernels,
two lookups of kernels that do not exist, three wrappers that were their twins, the family copies of three helpers
and of one rope table. A check of every kernel name the host looks up against the Metal sources finds none missing.

## Added for Muse Spark (2026-10-18)

A fifth family wrote nothing shared in its own folder: each operation another architecture runs went into the core
under a core name, and `models/muse/` holds the head's scale and softcap, which no other family has. The first
draft had put them beside the family's glue, as the four families before it had, and it was caught before
the commit; the rule in CONTRIBUTING.md is the authority, not the layout of the files that were there. What the core
gained, each a kernel and a `ds4_gpu_core_*` entry, tested against a double-precision reference at the model's
shapes (`make test-muse-kernels`):

- Attention over head-major f16 caches, `[n_head_kv][cap][head_dim]`, at head dim 64, 256 or 512 with grouped
  queries, causal by position or under a mask (`ds4_gpu_core_attention_tensor`, `core/ds4_core_attention.m`), and
  the one-row vec kernel run over a verify block's rows in one dispatch under a mask, each row's arithmetic the
  one-row call's (`ds4_gpu_core_attention_decode_rows_tensor`; Muse Spark's exact verify calls it);
  the head-dim-64 instances of the flash kernels beside the 256 and 512 ones (`core/core_flash_attn.metal`); the
  K/V store into such caches, linear or a ring (`kernel_core_kv_store_f16`), and a sliding window's mask over a ring
  (`kernel_core_window_mask`). GLM's and V4's own attention encoders stage their caches into this layout each call;
  a family with f16 caches can keep them in it.
  The ring holds twice the window (`2 * DS4_N_SWA`: Muse Spark's window is 2,048 rows, its ring 4,096), so a
  prefill chunk of up to 2,048 rows can be written before any row it still needs is overwritten. A rewind to position q stays exact only
  while every sliding layer still holds (q - 2047, q], that is while pos - q <= 2048; further back is a
  re-prefill. On a ring that has not wrapped yet, the window's keys include rows nobody has written, and a zero
  weight does not save such a row, because 0 x NaN is NaN: the kernel test found window attention reading the
  unwritten rows before any launch (2026-10-18). `kernel_core_window_mask` counts a key valid only when its
  position is at least 0 and inside the window, and the key count covers only the rows written so far. A family
  that keeps a ring tests its attention with fewer keys than the window, across the wrap, and with a chunk that
  straddles the wrap.
- The norm-preserving residual, `alpha * stream + beta * rms_norm(branch * scale)` (`kernel_core_rms_norm_residual`),
  and a weightless row norm with a sigmoid gate (`kernel_core_rms_norm_gate_rows`; Qwen3.8 gates its attention output
  the same way inside its own kernel), in `core/core_norm.metal`. At one to eight rows the residual and the RMS norm
  that reads it next (the FFN norm after the attention residual, the next layer's attention norm after the FFN
  residual) run as one threadgroup a row (`kernel_core_rms_norm_residual_norm`, `ds4_gpu_core_rms_norm_residual_norm_tensor`):
  its first 256 threads take the residual's sum of squares in the two-dispatch kernel's lane map and order, every
  thread writes its rows of the residual as the apply kernel does and sums them in the norm kernel's order, so both
  outputs keep the two dispatches' bits and the residual's apply and the norm's dispatch go.
  `DS4_METAL_DISABLE_RESIDUAL_NORM_FUSED=1` runs the three dispatches.
- The routed-expert step's sigmoid router (`kernel_core_moe_router_sigmoid_topk`: sigmoid scores, the top k by score
  plus a bias, the unbiased scores normalised over a floor, the rule DeepSeek V4 follows in its own fused kernel) and
  a reduce with a per-slot norm (`kernel_core_moe_reduce_norm`: each slot's row scaled by a norm weight and
  normalised before its route weight), a kernel of its own so the plain reduce every other family runs keeps its bits,
  in `core/core_moe.metal`. The experts themselves run on the core's one-row and tiled entries as they are.
- A decode token's projections of one input, or of inputs of one width, as one dispatch. Three Q8_0 ones go through
  `ds4_gpu_matmul_q8_0_multi_decode_tensor` (`kernel_mul_mv_q8_0_f32_multi3`, a grid slice a matrix; GLM-5.3's KDA
  and low-rank projections, Muse Spark's k, v and gate). Up to four, each Q8_0 or Q6_K, go through
  `ds4_gpu_matmul_join_decode_tensor` (`kernel_core_mv_join4`, `core/core_rows.metal`, 2026-11-09): the matrices'
  threadgroups lie end to end along the grid, none empty, and each calls its format's one-row function with that
  matrix's arguments (`kernel_mul_mv_q8_0_f32_impl`, `kernel_mul_mv_q6_K_f32_impl<2>`), so a row's sum is written
  by the statements the one-row dispatch runs. For two to eight Q8_0 rows (`DS4_CORE_MV_JOIN4_ROWS`, on by default),
  `ds4_gpu_matmul_join_rows_tensor` (`kernel_core_mv_join4_tok2..8`, `core/core_rows.metal`, 2026-11-25) joins two to
  four Q8_0 matrices of one input width into a single grid calling `kernel_mul_mv_q8_0_f32_tok_impl` bit for bit,
  cutting dispatch count and raising threadgroup occupancy on verify rows in HY4-Flash's main layers and DFly2
  drafter. For one to eight Q4_K rows (`DS4_METAL_Q4_MV_JOIN`, on by default), `ds4_gpu_matmul_join_decode_tensor` and
  `ds4_gpu_matmul_join_rows_tensor` dispatch `kernel_core_mv_join4_q4_K_tok1..3` (tiled along `grid.y` at `T <= 3` to
  stay below the Apple GPU register-spill cliff), calling the same `core_q4_k_subchunk_accum<T>` helper as
  `kernel_mul_mv_q4_K_dense_tok1..3_f32` (`DS4_METAL_Q4_MV_TOK`, on by default; `ds4_gpu_matmul_q4_K_decode_rows_exact_tensor`
  and `ds4_gpu_matmul_quant_kslice_rows_tensor`) so every 1..9 row decode/verify and joined Q4_K matvec (GLM-5.3 DFly2's
  `attn_q_a + attn_kv_a_mqa` and `acorr` `ac_q_in + ac_kv_in + ac_block_gate`) stays 0-ULP bit-equal across row counts
  without touching `kernel_mul_mv_q4_K_f32_impl` (routed MoE). `kernel_core_fill_causal_keys`
  (`ds4_gpu_core_fill_causal_keys_tensor`, `core/core_rows.metal`, `DS4_GLM_DFLY2_GPU_KEYS`, on by default) fills up to
  three dense causal key tables and optional `ac_sel` in one GPU dispatch when `at <= dense_limit`. An item may name its own input of the call's width (the item's `x`;
  empty takes the call's); HY4-Flash joins its expert up projection (from the routed experts' sum) and its shared
  expert down (from the shared SwiGLU) so, two 1,536-wide rows into 3,072 outputs each. The dispatch takes the Q8_0
  one-row call's simdgroup count, because
  a Q8_0 row's walk is split across them and the count is part of its sum; a Q6_K simdgroup sums its two rows alone,
  so the count only says which rows it takes, and its rows run eight a threadgroup there where their own dispatch
  has four. The entry refuses, and the caller keeps its separate calls, for any other format, an output over
  65,536 rows (the Q8_0 one-row call changes its simdgroup count there), a Q6_K matrix whose rows do not fill its
  threadgroups or whose input is not whole 256-blocks, `DS4_METAL_DISABLE_Q4_MV_CLASSIC` (the Q6_K one-row call is
  then another kernel), and inside a rounding bracket. Muse Spark joins its q (Q6_K in the published files, Q8_0 in
  others), k, v and gate so, alone and on a rank's head rows under the attention cut: four projections a layer were
  two dispatches and are one. It says so once (`ds4: Muse Spark's q, k, v and gate projections in one dispatch
  (8192 -> Q6_K 8192, 1024, 1024, 8192)`, its own shape); `DS4_METAL_DISABLE_MUSE_QKVG_ONE_DISPATCH=1` gives q its
  own dispatch again beside the three (`ds4: Muse Spark's k, v and gate projections in one dispatch`), and
  `DS4_METAL_DISABLE_MUSE_KVG_ONE_DISPATCH=1` gives each of the four its own. Under fast math the Q6_K function
  called from another kernel is exact only where the test has passed: `make test-muse-kernels` holds the join to the
  four one-row calls bit for bit at 8192 -> 8192, 1024, 1024, 8192 with q as Q6_K and as Q8_0, whole and at every
  rank's head rows of every world from two to sixteen ranks, the outputs and a guard after them poisoned first.
- **Rejected one-token Q8_0 output grouping (2026-11-23).** The shared matvec and the join's Q8_0 items keep two
  output rows per threadgroup.
  HY4-Flash's 8K decode timeline on the M5 Max (measure16/17), weight bytes a token over kernel time:
  `kernel_mul_mv_q8_0_f32` at 1,536 threadgroups (attention output 16,384/8,192 -> 3,072, dense down 13,824 ->
  3,072) 43 x ~88 us at 526 GB/s, at 8,192 threadgroups (q_b 1,024 -> 16,384) 30 x 36.4 us at 489 GB/s;
  `kernel_core_mv_join4` at 8,992 threadgroups (3,072 -> 1,024 + 576 + 16,384) 559 GB/s, 4,960 533, 2,304
  (3,072 -> 3 x 1,536) 478 and 3,072 (1,536 -> 2 x 3,072) 442, where the BF16 head reaches 592 GB/s. With two rows
  a threadgroup every lane loads its eight input floats a block for two rows' 17-byte blocks (32 bytes of input
  against 34 of weights), and the attention output's 1,536 threadgroups each stream the whole 64 KB input.
  The four- and eight-output instances were bit for bit at the tested shapes, but did not improve real decode.
  In the measure17/18 comparison on the M5 Max, four rows ran the attention output at 3,824 µs per token
  against two rows' 3,884, q_b at 1,147 against 1,104 and the joins within 1–4% either way: 11,662 µs total
  for Q8_0 against 11,641. Eight rows ran the attention output at 3,926, q_b at 1,175 and every join slower.
  The input reloads were not what held them. The opt-in grouping and its instances are gone. In a partial final
  two-output threadgroup, the inactive output reads the last live weight row and is not written. BF16 rounding,
  mixed Q6_K join grouping, HY4-Flash's q_b/KV fold ride and separate multi-token dispatch are unchanged.
  Reading each lane's quants as four ushort loads instead of eight bytes (`_w` instances) was tried and not
  kept: bit for bit, but on the measure20 8K timelines (2026-11-22, the M5 Max) the Q8_0 matvecs and joins ran
  10,370 us a token against 10,418 narrow; the attention output already streams at ~594 GB/s.

Each family's own form of these (V4's router, Qwen3.8's gate, the staged caches) moves onto the shared one in a
landing of its own that carries its score, as the list below says of every operation.

Under a sliding window most of a row's key blocks are closed (2026-10-31). The flash kernel read its block map one
entry a step and waited on each read before skipping; it now finds the next block with work 32 entries a step and
runs the same blocks in the same order, and its causal form stops at the first block past the last query. Muse
Spark's prompt kernel on the tensor units scored every 128-key tile of its ring; it now skips a tile the mask closes
for every token of the threadgroup (`DS4_CORE_ATTN_SKIP_CLOSED=0` computes it), which leaves the sums as they were.
Every thread takes the same branch after the barrier: the tile's open flag alternates by the iteration's parity, so
a simdgroup that has read this iteration's flag has passed the barrier the next iteration's writers wait at.
Both are exact: every family alone through the app gave main's texts and every layer's hash (Muse: texts, and the
same with every tile computed; `make test-muse-kernels` holds the tiles both ways bit for bit). Timed alone on the
M5 Max, Muse's prompt attention 1.53-1.56x and V4's raw-window attention about 1.1x; through the app on the Studio,
Muse Spark's prefill 1.018x at 2K, 1.023x at 8K and 1.007x at 32K, DeepSeek V4 1.008-1.012x from 2K, the others
level. The rest of V4's gap to a windowed tensor-unit kernel is its simdgroup D512 kernel, not the window.

DFlash 2's drafter moved here when Muse Spark took it beside GLM (2026-11-14): its kernels
(`core_dflash.metal`, `kernel_dflash_*`) and their wrappers (`ds4_core_dflash.m`) unchanged, and its host side in
`ds4_core_dflash.c` -- the drafter's state (`ds4_dflash_draft`), the capture of a target layer's rows, the commit of
captured rows into the drafter's key and value ring, the draft pass over the block and the path selector. The draft
pass reads the target's embedding and head through the family (`ds4_dflash_target`), and applies the drafter's head
transform to the candidates' scores (a scale and a softcap; GLM's files carry none). The shared session API over it
(`ds4_session_dflash_*` in `ds4.c`) is what the pipeline's captures and verify commits call, through the family's
`stage.dflash` and `stage.dflash_commit`. Muse Spark drafts through the window with it on one machine and on a
tensor world's leader, and through `ds4_spec_dflash_pipeline_cycle` on a pipeline's coordinator. In `core_dflash.metal`,
`kernel_dflash_attn_out_fast` (`DS4_DFLASH_ATTN_OUT_FAST`, default on) tiles `exp(score - max)` cooperatively across
the head-dim threads and steps ring slots without per-key modulo divides (0-ULP bit-exact), and
`kernel_dflash_topk_split` + `kernel_dflash_topk_merge` (`DS4_DFLASH_TOPK_FAST`, default on for `n >= 4096`) split
vocabulary top-k across 32 threadgroups per row (0-ULP bit-exact including index ties). For `head_dim` 64 and 128,
`ds4_dflash_draft_pass` (Muse Spark, GLM-5.3) and `ds4_dspark_draft_pass` (Ergo) use fused GQA-grouped Split-K
FlashDecoding (`ds4_gpu_dflash_attention_flash_tensor`, `DS4_DFLASH_ATTN_FLASH`, default on): `kernel_dflash_attn_flash_part`
and `kernel_dflash_attn_flash_reduce` drop the materialized scores buffer and share each KV ring tile across all GQA
query heads and block rows, while wide-window DSpark (`dw->is_dspark`) stores its KV ring head-major in BF16 via
`ds4_gpu_dflash_store_kv_bf16_tensor` (`DS4_DFLASH_KV_BF16`, default on) and dispatches `kernel_dflash_attn_flash_nax_part`
(`DS4_DFLASH_ATTN_NAX`, default on) on M5 tensor units when `rows * gqa >= 16`.

Head-major `D=64` unmasked causal decode and multi-row verify attention (`core_attention_head_major` in
`ds4_core_attention.m`, for `pos0 >= 4096`) runs `kernel_core_attn_decode_nax_d64_t{1..4}` +
`kernel_core_attn_decode_nax_merge_d64` in `core_gqa_attention.metal` (`DS4_CORE_ATTN_DECODE_NAX`, default on) on M5
tensor units: `2*NTILES` simdgroups share one cooperative K/V threadgroup load per KV head across all GQA query heads
and 1..8 verify rows with register-resident `Q`, split across key blocks (`split_k = 1024/2048` by cache capacity) so
long-context full-attention decode saturates memory bandwidth without adding dispatch overhead at short context or on
sliding-window layers (`ds4_gpu_core_attention_decode_causal_ok`).

## The verify window (2026-10-18)

The host code around the kernels is the core's too (CONTRIBUTING.md). Every family's speculative decoding runs one loop:
verify the token in hand and the drafts after it, keep the drafts the target agrees with up to the first it does not,
put the state back to the kept rows, draft again. GLM's MTP chain and DFlash, V4's and V4.1's DSpark and Qwen3.8's
MTP each ran it in their own code. `core/ds4_core_spec.c` is that loop, once (`ds4_spec_window_cycle`): windows of up
to 16 rows (`DS4_SPEC_WINDOW`), verified in forwards of at most eight on the family's row-exact path, a later forward
only when every draft of the earlier ones was kept, a drafted stop never kept, and its counts and line
(`ds4_spec_window_print`). A family plugs in only what touches its own state (`ds4_spec_window_ops`): its plain
step, its forward of some rows, putting its state back, its drafter. How many drafts a cycle asks the drafter for is
the window's too: a depth rule over a moving rate of its drafts kept (3, then 6 past 0.8, 8 past 0.74, back below
0.62 and 0.65; 3 or 7 on a pair; `DS4_SPEC_WINDOW_DEPTH=rate`), a fixed depth (`DS4_SPEC_WINDOW_DEPTH=N`), or a cost
rule for a machine whose drafts' rows are not nearly free (`=cost`: the depth with the most expected tokens a
millisecond, from each draft's chance of being kept and each depth's measured cycle time). A family whose verify rows
measured dear against its plain step takes the cost rule unless `DS4_SPEC_WINDOW_DEPTH` names another (`by_cost`:
Muse Spark, alone, on tensor ranks and at a pipeline coordinator); any other value of that variable is said once on
stderr and leaves each family's rule. Each draft's chance of being kept, given the ones before it were, is its kept
and judged counts beside two counts of the chance one draft shallower (0.6 for the first draft), and the counts fade
by 0.95 for every token the window passes, a verified cycle's kept tokens and each plain step it takes alone: the
estimate remembers about twenty tokens, so a fall in the keep rate shows within a few cycles, a depth the window has
stopped offering drifts back to the depth below it, and evidence from before a stretch of stepping alone has faded
by the time the next forced draft is judged. The cost table
lives in the session, so its first search over
the depths runs once a server slot: it measures depth 1 first and climbs one depth at a time while each measures
more expected tokens a millisecond than the one below, then takes the best measured depth; a depth past the stop is
measured only by the probe one deeper than the best every eighth cycle (one shallower four cycles later), so a
stream never verifies eight rows to learn that two are best. Every window leaves its first verified cycle untimed:
its drafts' keeps are counted but its time enters no depth's cost, because a session's first cycle sets a depth's
price outright and, under a rule that steps alone when no depth pays, one slow first cycle stops drafting until a
forced draft measures that depth again, up to 64 plain steps later. (The Studio with the MacBook Pro as the second
rank, 2026-11-15: a V4.1 tensor pair's first request after a fresh install kept no draft in 63 steps, `drafts
steps=63 accepted=0`, where the same request minutes later, its pages warm, drafted from its first cycle, a first
verify of 25.2 ms, at 80.7 t/s.) A family whose plain step and keep feed its
drafter sets `steps_alone` (Muse Spark, V4.1; Qwen3.8 writes its MTP rows only inside the draft call and GLM-5.3
Flash primes its last kept row there, so a skipped draft would leave holes in the one and restart the other), and
its window, sampled or greedy, keeps either rule's depth only while some
depth up to it expects more tokens a millisecond than a plain step does (each depth's measured cycle, drafting
included, against the measured plain step, both plus the caller's time between cycles); otherwise the window steps
alone and forces a draft to learn whether drafts pay again once the plain steps since the last one are worth 333
times the least loss it expects from a drafted cycle (that cycle's time less its expected tokens' worth of plain
steps), never sooner than eight plain steps and never later than 64; a call that pays starts the count again, and a
forced draft's outcome counts twice. A forced draft offers the rule's depth, under the cost rule no deeper than the
best measured one, and its time enters its depth's cost as any cycle's does.

Muse Spark sets two more hooks (`guard` in its window's ops, `spec.shadow_draft` in its family ops); V4.1, GLM-5.3
Flash, Qwen3.8 and V4 set neither and take the rule above unchanged. The guard runs in every Muse mode: it measures
what drafting realises in the session itself rather than what the estimate believes. Each drafted cycle (forced
drafts aside) is entered with its wall time, the draft pass included, plus what the plain step after it took over
the plain average (the step a verify slows), against the tokens the estimate expected of its depth. Once 16 cycles
together cost no less a token than the plain average, the guard closes: the window steps alone, forced drafts and
shadows still run, and when the rule would draft again it drafts only in a trial of 8 cycles, the first after 64
plain steps, then after 128 every time; a due trial waits for the first step on which the rule would draft (the
rule's pause every 32nd step is a no, and every back-off is a multiple of 32, so a trial dropped on a no could
never come again). A trial that costs at least 2% less a token than a plain step reopens
the rule. At a pipeline the guard also closes when the 16 cycles cost 5% more for each token actually kept than
the plain average, and a trial reopens only when its kept tokens clear that bound too. A guarded window pauses
every 32nd drafting step whatever drafting gains: at a pipeline the pause is two plain steps, the first carrying
the verify's after-step excess and the second feeding the plain average; off a pipeline the step after a verify
feeds the average itself. One step's sample, and the after-step excess, are capped at twice the plain average, so
one slow step (a replayed stage failure timed as a step) cannot set the price every guard judges against and leave
a pipeline drafting at a loss until restart. A new request, a restore, a rewind or an invalidation clears the
pending after-step and brings a back-off of 128 down to 64. Alone, on a tensor pair, under Co-Prefill and in
batched launches Muse runs the rule and forced drafts above with the guard, with one exception: a window drafting
more than 1.5 times faster than plain steps, which the rule above lets draft every cycle, also pauses one step in 32.
`DS4_SPEC_WINDOW_TRACE=1` prints a line when the guard closes, starts a trial or reopens (`ds4: spec guard closed
at pos=... after N cycles: X ms a token against Y plain`), and the window's summary line counts `closes=` and
`trials=`.

At a pipeline coordinator (`pipeline` in the window's ops: a distributed session) three prices follow the mode: the
plain step's is a slow average of the plain steps (each moves it 1/32), so the rows a decode overlap guesses and
keeps count at their share and the unguessed step after each verify does not set it; a depth not yet measured is
priced on the line through the two nearest measured below it, a plain step plus the pass standing as depth 0, so
each further row costs the marginal row measured there and every depth carries the pass; and a depth the search
climbs to is asked only when its own expected tokens a millisecond beat a plain step's, otherwise the best depth
that does. A fifth of what the plain
step after a cycle took over the plain average is added to that depth's price. Drafting that has stopped resumes
only once some depth beats a plain step by 3% and the first draft has at least four judged counts behind it. A
pipeline does not force drafts: it probes with shadows. When the rule would force a draft, the window steps alone
and marks the next step; right after that step's row is sent, the coordinator runs the draft pass from the step's
token in place of the decode overlap's guess (`ds4_session_spec_shadow`), verifies nothing, and scores the pass's
drafts against the tokens the following plain steps produce, each a judged count for its depth until one misses
(the first draft's counting twice), which is what verifying them would have judged, greedy or sampled. Before a
shadow is scored every count fades by 0.9, so a shadow's evidence fades by 0.9 a shadow and a session that has
stepped alone for long can resume. A shadow's price is what the two plain steps after it took over the plain
average (moving 1/8 a shadow); the gap between shadows is the smaller of 1000 times that price and 333 times the
least expected loss, in plain steps, halved for each shadow in a row whose first draft matched (three times at most),
never under eight plain steps nor over 128.

Reasons, measured. The pipeline's prices: the Studio and MacBook Pro pair, two stages, 2026-11-15, build 252753ce9,
before those prices, forced drafts of 2, 3, 1 and 2 on a prose request at the cap kept none, about 240 ms;
a code request drafted 25 cycles, keeping 32 of 63 drafts at 71-147 ms a verify against a 44.4 ms step, for 21.8
t/s against 22.4 drafter-off. Its depth-1 cost was the 118.7 ms first sample of a 414-token warm-up request where
the cycle runs 83, and one forced draft that kept its block lifted the chances to 0.8-0.9 where the request kept
0.68-0.75. The guard and shadows: the same pair, 2026-11-15, with those prices in place, two stages read 22.3 and
21.5 t/s against 22.9 and 23.1 drafter-off while drafting nearly every step, its cycles realising 44.6 ms a token
against 43.5 plain where the rule believed they paid; and with those prices in every mode, Muse alone on the Studio
fell from 34.9 to 28.5 t/s on one code text. Real probes at a pipeline verified rows that cost a two-stage cycle;
a shadow costs a pass the overlap's guess would have used. A window without the guard steps alone once in every 32
drafting cycles to keep the plain step's time current while drafting leads it by less than half; a guarded one
pauses every 32nd whatever the lead, as above (`DS4_SPEC_WINDOW_PLAIN=0` drafts every cycle).
Bounds (`tests/test_spec_window_depth.c`, eight sessions each, the worst given): at two stages' measured prices (a
44.4 ms step, verifies of 2 to 5 rows at 71, 97, 115 and 147 ms, a 12 ms pass) sessions kept 0.3 and 0.7 make at
least 0.995 and 0.992 of plain stepping's tokens a millisecond, one kept 0.9 drafts and makes at least 1.10, and at
the realised cycles (a 43.5 ms step, 67.8 / 89.9 / 111.4 ms) one kept 0.7 makes at least 0.992; the window resumes
within 400 plain steps of a rise from 0.45 to 0.9 and steps alone within 12 verifies of the fall back (16 for a fall
to 0.6); at a tensor pair's prices it drafts and makes at least 1.052 (1.064 in the run of 2026-11-15, the fake's
clock); at Muse alone's (a 38 ms plain step, an 11.7 ms pass, verifies of 51 ms and 14 more a row) it resumes
within 150 and stops within 24. On a DFlash pipeline whose
family moves capture rows (`spec.dflash_capture_rows`: Muse Spark), a plain step at position p captures the
coordinator's target layers into feature row p modulo the buffer's rows (the prefill chunk, 2048), the later stages'
captures ride back with the logits into that row, and the row joins a backlog of held rows
(`ds4_session_dflash_hold`, `ds4_dflash_draft_hold`): a plain step runs no ring commit. The backlog is committed in
one multi-row commit, in two pieces where it wraps the buffer (`ds4_dflash_draft_settle`), by the next draft pass, a
verify's ring commit, any eval whose capture rows would land on a held row, and, right after a step's row is sent,
when the next position's row is held (`ds4_session_dflash_room`), once in 2047 plain steps; the ring then holds every
position's features before anything reads it. The decode overlap runs with the drafter loaded: its guessed row
captures into row p+1 modulo the buffer, which that room check has freed. Batched pipeline sessions
(`DS4_DIST_SESSION_OVERLAP=1`) make the same room after each session's send, and three stages take the same path, the
middle stage's captures merged into the last stage's result (`tests/test_spec_window_depth.c` models the backlog with
the guessed row ahead). The plain step
measured is the drafted session's own: the rule keeps a drafted session from
falling below that step. (The Studio and MacBook Pro pair, 2026-11-15, build 806447c: the coordinator's plain-step
buffer measured 23.25 ms with the drafter against 23.36 without, and an extra 22-dispatch buffer of 0.89-0.92 ms, the
ring commit with its own wait, ran after every step; three stages stepping alone ran 48-49 ms a step against 44.2-45.2
drafter-off.) A family whose drafter drafts its whole block from
the parent alone and whose draft call keeps no state of its own sets `block_drafts` (Muse Spark's DFlash; V4.1's
DSpark sizes its held rounds inside the draft call, so it does not): its window asks for the chosen depth alone and
offers it. With `DS4_SPEC_WINDOW_SPARE=1` it also asks for one draft for the check on the verify's next token and one
spare, at most the block; when the verify keeps every offered draft and its next token is the stored next draft, the
next cycle offers the stored spare without a pass (`reused` on the window's summary line), and such a cycle enters
the cost table with the time of the pass it reused, so every depth's cost holds one whole pass. A window holding
sampled rounds asks for the chosen depth alone. With
`DS4_SPEC_WINDOW_COPY=1` a history whose
latest tokens repeat drafts what followed the longest repeated suffix (eight tokens down to three), up to fifteen
drafts, whenever that reaches further than the drafter would; the matcher is `context_copy_proposal` in `ds4.c`, the
one Qwen3.8's four-row copy cycle used. Beside it:

- The row cap of the few-row matvecs and the routed-expert step (`ds4_gpu_set_verify_rows_exact(rows)`, read back by
  `ds4_gpu_verify_rows_exact`): a verify's dispatch of at most that many rows keeps the decode path's lane maps and
  kernels, so each committed row is the bytes one-row decode makes. It was a flag for Qwen3.8's 3/4-row verify; that
  verify sets 4, which is the flag's old reach, and a window sets 8. The F16 rows under it
  (`ds4_gpu_matmul_f16_rows_exact_tensor`, `kernel_mul_mv_f16_f32_4[_nr1|_nr4]_tok<n>`) take the one-row kernel's
  outputs a threadgroup for the shape (`ds4_gpu_f16_mv_nr0`: one on M5 up to 1,024 outputs, four at 512 or 1,024
  outputs from 4,096 inputs, else two); before 2026-11-01 a one-output shape fell back to a dispatch a row, which
  Qwen3.8's HC down projections (10240 -> 320, 97 a verify) paid at three and four rows.
- Qwen3.8's HC down projections at three to eight rows under that cap (`qwen4_hc_down`, at the down call of
  `qwen4_graph_hc_mix` and of the session batch's fused FFN mixer `qwen4_batch_ffn_mix`) take two outputs a
  threadgroup (`DS4_METAL_QWEN4_HC_DOWN_NR0=1` takes the rows kernel's own grouping, one on an M5, `=4` four; read
  once). On the M5 Ultra (2026-11-13) a call at eight rows took 34.2 us with two against 44.7 with one, at seven
  30.1 against 37.8, at four 29.5 against 47.3, two rows the same either way; on the M5 Max 39.9 against 54.5 at
  eight and 33.2 against 36.5 at three. The grouping goes
  through
  `ds4_gpu_matmul_f16_rows_exact_nr0_tensor`: the same kernels (`kernel_mul_mv_f16_f32_4_tok<n>`, `_nr4_tok<n>`)
  with the grouping forced and refused where the width is not a multiple of it. In the source an output's sum is
  the same blocks, lanes, simdgroup count and reduction at any grouping; under fast math that is not a proof (the
  F16 projection's rows below), so `make test-qwen4-kernels` holds groupings one, two and four to the one-row call
  bit for bit at 10240 -> 320, two to eight rows, and a grouping is exact only on a GPU where it passed. The other
  callers of `ds4_gpu_matmul_f16_rows_exact_tensor` (V4's indexer query rows, Qwen3.8's `qwen4_gemv_rows`) keep
  `ds4_gpu_f16_mv_nr0`.
- The F32 one-row matvec and its exact rows (`ds4_gpu_matmul_f32_tensor` at one row,
  `ds4_gpu_matmul_f32_rows_exact_tensor`, `kernel_mul_mv_f32_f32_4[_tok<n>]`) on an M5 take four outputs a
  threadgroup from 2,048 inputs at 256 to 1,024 outputs (a multiple of four), and as many simdgroups as there are
  16-block groups (other chips keep their grouping: it was timed only on the M5 Max)
  (`ds4_gpu_f32_mv_wide`): HY4-Flash's router (3072 -> 512) ran 512 threadgroups of eight simdgroups, two of them
  without a block, 23.6 us at ~267 GB/s. Four outputs took 18.1 us per layer at 8K decode (742 us/token,
  ~348 GB/s; M5 Max measure20, 2026-11-22). An output's lanes own the same blocks at any grouping, and a
  dropped simdgroup only ever owned none (it is dropped only below 4,096 inputs, where eight simdgroups give each lane at
  most one block), so its partial is the +0 the zeroed slot already holds. `DS4_METAL_PLAIN_MV_NR0` still forces
  the old grouping. The shapes it reaches are the f32 routers (HY4-Flash, V4.1's 5120 -> 384, and GLM-5.3's,
  Muse's and DeepSeek V4's where their gate is F32 and that wide); V4.1's HC and indexer projections and HY4-Flash's
  stream gates and indexer weights have fewer than 256 outputs and keep one. `tests/test_hy4_kernels`
  (`test_f32_matvec`) holds 3072 -> 512, 5120 -> 384, 2048 -> 256 (four simdgroups), 4096 -> 256 and 6144 -> 256
  to the old grouping and to exact batches of two to eight rows bit for bit. Under fast math this is not a proof:
  a grouping is exact only on a GPU where it passed.
- The F16 projection's exact rows (`ds4_gpu_matmul_f16_tensor_impl` with `exact_rows`, V4.1's
  `ds4_gpu_dsv41_projection_rows`, or a call under the cap above): two or more rows run
  `kernel_mul_mv_f16_f32_4_rows<R>`, eight rows a threadgroup and the rest in one smaller instance (a single row
  left over takes the one-row kernel itself), two outputs a threadgroup. A weight block is held in registers for
  the threadgroup's rows, and each row is walked with the one-row kernel's simdgroup count, lanes, half4 loads
  and reduction. Under fast math that walk is not a proof: four outputs a threadgroup, the same expression,
  parted from the one-row bits at 5,120 wide on the M5 Max and the M5 Ultra (2026-10-31), and two kept them.
  `make test-core-f16-rows-exact` holds the path to the one-row call bit for bit at the callers' shapes, and the
  path is exact only where it has passed; a new shape or output grouping is a new case for it.
  The first call that takes the rows kernel says so on stderr, once a process (`ds4: F16 exact rows: 2048 rows of
  5120->512 in the rows kernel (eight rows and two outputs a threadgroup)`, its own rows and shape);
  `DS4_METAL_DISABLE_F16_ROWS_EXACT=1` runs the old grid of one-row dispatches and prints nothing.
- The HC weighted sum over rows (`ds4_gpu_hc_weighted_sum_rows_tensor`, `core/ds4_core_hc.m`): no new kernel, the
  one-row entry's `kernel_core_hc_weighted_sum` (its `_rbf16` store inside a bracket) with the row count, the
  output's row stride and the weights' row stride given by the caller instead of read from the output's size, so
  the rows may land every n-th row of a buffer and may share one weight row (stride 0). Each output float is one
  thread's sum over the row's streams, the row taken from the grid position, so a row's bits are the one-row
  call's. DeepSeek V4.1's verify rows use it for the drafter's captures (every third slot of its feature ring, one
  mean for all rows) and the verify head's collapse (weights from each row's split), and beside it run the rows
  forms of what its per-row loops dispatched: the Engram projection (`ds4_gpu_matmul_narrow_rows_tensor`) and gate
  with the rows seam after them (switch `seam`), and behind the switch `rowsloops` the indexer weights and the
  compressor's publish (the F16 exact rows above, `ds4_gpu_dsv41_pool2`, `ds4_gpu_rms_norm_weight_rows_tensor` in
  the one-row call's bracket, `ds4_gpu_dsv41_rope_stride`, the packed stores), the captures and the head;
  `DS4_METAL_V41_FUSE_OFF=rowsloops` (or `seam`) restores the dispatch a row.
  Layers with no compressed cache keep a dispatch a row: the rows attention's staging gathers selected compressed
  rows and refuses a layer without them, and the one-row raw path has no rows form.
  The E4M3 rows entry (`ds4_gpu_matmul_e4m3b_rows_tensor`) reads the weights once for its rows. While every lane
  of the one-row kernel takes a single step over the row (up to 512 inputs a simdgroup, 4,096 at eight) it runs
  the multi-token kernel (`kernel_mul_mv_e4m3b_f32_4_tok<R>`), which has kept the one-row bits at those shapes
  at every row count. At the Engram projection's shape (6144 -> 25600), where half the lanes sum two steps, that
  kernel kept them at 2-6 rows and parted at 7 and 8 (M5 Max, 2026-11-09, two rounds), so a wider row of 2-8 rows
  runs `kernel_mul_mv_e4m3b_f32_4_held<R>` (the form `held`), the F16 exact rows' structure: a step's codes and
  scales in registers for the threadgroup's rows, each row then loading its own inputs and running the one-row
  kernel's statements and reduction, two outputs a threadgroup. A wide shape whose one-row call does not write
  two outputs a threadgroup, and every wide row under `DS4_CORE_E4M3_WIDE_ROWS=grid`, takes the form `grid`: the
  one-row kernel itself over a grid of the rows, one dispatch, the one-row call's bits by construction, the
  weights read a row at a time. The first wide call in each form says so on stderr (`ds4: E4M3 wide rows: 3 rows
  of 6144->25600 in the held form`, its own rows and shape); a value of the switch that is neither form is named
  once and the default runs.
  `held` became the default on 2026-11-09. In the kernel test on the M5 Max it parted nowhere at 2-8 rows and
  took 357.3 us at four rows against the grid's 759.4. Through the app (pair pinned and the Studio alone) every
  row's stream hash at every layer was equal to the grid form's on the M5 Max (8,320 lines, none differing), to
  the M5 Ultra's (8,320 lines) and, the Ultra alone, to the per-row reference with the fuses off (5,063 lines),
  four texts equal, and the pair's step read 26.13 / 35.09 / 26.83 / 34.16 ms against the grid's 26.52 / 36.23 /
  27.26 / 34.80. It is exact only where it has passed; a new wide shape is a new case for the check.
  What was taken out with that, none of it needed once `held` had passed (the same kernel test, four rows, against
  the grid's 759.4 us): the multi-token kernel kept to the row counts it had held, seven and eight rows as two
  dispatches of four and three or four (`tok6`, 406.4 us, parting nowhere); the one-row kernel's own function
  called once a row inside one threadgroup, the codes read again each row (`walk`, 649.4 us, parting nowhere); and
  the multi-token step with the order of a lane's sum fixed in the source by an integer exclusive-or between the
  float adds, a step's partial summed from zero and then added (`steps`, which parted) or the dots added one after
  another (`chain`, 481.4 us, parting nowhere).
  `tests/test_deepseek41_metal --rows-loops` and `--e4m3-rows` hold each to the per-row dispatches bit for bit at
  1-8 rows. `--e4m3-rows` also holds `held` and `grid` by name (`ds4_gpu_matmul_e4m3b_form_tensor`, for tests) at
  6144 -> 25600 for every row count 2-8 over eight rounds, the outputs poisoned first, each on its own line with
  its time at four rows against the grid's (medians of nine batches of sixteen calls).
  V4.1's DSpark drafter runs its block's rows the same way (switch `draftrows`; no new kernel but its attention's
  staging): one rounded expand
  after the FFN, the routed experts' rows form (`ds4_gpu_routed_moe_rows_tensor`, which now also takes rows while a
  tensor leader's expert sharding is suspended, the world being one there) and the head's rows sum;
  `tests/test_deepseek41_metal --draft-rows` holds each to the per-row calls at 2-16 rows. Its attention does not
  fit the rows attention's staging, which slides the window a row and gathers selected compressed rows: every
  drafter row attends the same keys, one ring span and the block's own rows. It has the rows entry
  `ds4_gpu_attention_decode_heads_span_rows_tensor` (`core/ds4_core_attention.m`): one staging dispatch
  (`kernel_core_flash_kv_stage_span_f16_rows`, `core/core_cpy.metal`: the span from its ring start, wrapped or not,
  then the block's rows, each float4 to half as the one-row path's copies convert it, the last partial group of 32
  keys and its mask into the pad slots, written once for every row in the layout the rows attention's staging
  leaves), then that entry's flash vec (`ne03` the rows) and reduce: three dispatches for a block of 2-8 rows
  where a call a row was four to six a row. `DS4_V41_DRAFT_ATTN_KEYS=shared` stages one copy of the keys and has
  every row's threadgroups read it (`ne_12_3` 1); the default stages a copy a row. The entry refuses, and the
  drafter keeps its call a row, without the persistent zero mask (an M3 or M5), with a rope or an epilogue armed
  for the reduce, or over 8 rows. The same test compares each form's heads with the per-row calls' bit for bit
  (64 heads, blocks of 2-8, rings of 128 and 4096, the span wrapped and not, the keys at and off a multiple of 32,
  one to four simdgroups a threadgroup) on a line a form; a form is exact only on a GPU where its line reads zero
  parted, and only the default form's line decides the test.
- Under that cap a Q8_0 matvec of two to eight rows (`ds4_gpu_matmul_q8_0_legacy_tensor`) runs the multi-token
  kernel `kernel_mul_mv_q8_0_f32_tok<R>`, except where `make test-core-q8-rows` timed the rows kernel
  `kernel_mul_mv_q8_0_f32_rows` (four outputs a threadgroup, each lane's weight block in registers for every row,
  the one-row kernel's lane map, simdgroup count, sum order and reduction) at least 10% faster on that GPU:
  `ds4_gpu_q8_rows_wins`, a table of devices, row counts and the least K and outputs that won. Both kernels give
  every row the one-row call's bits at every shape the files run, so the table is a speed choice only; a row
  count, a device or a split's K-slice rows (`ds4_gpu_matmul_q8_0_kslice_tok_tensor`, whose simdgroup count is not
  the whole matrix's) the test has not timed take the multi-token kernel, and a row of the table comes from that
  GPU's own timing lines, never from another GPU's or a like shape's. `DS4_METAL_DISABLE_Q8_ROWS_REGS=1` runs the
  multi-token kernel everywhere.
- The exact verify rows (`ds4_gpu_matmul_q8_0_decode_rows_exact_tensor`) choose, at two to eight rows, among the
  multi-token kernel `kernel_mul_mv_q8_0_f32_tok<R>` (two outputs a threadgroup, unrounded, dispatched at the
  one-row call's simdgroup count), that rows kernel, and the one-row kernel on a grid of rows
  (`kernel_mul_mv_q8_0_f32_grid_rows`): all three run the one-row kernel's walk at its simdgroup count, and
  `make test-core-q8-rows` held each to the one-row call's bits at every shape it runs and one to eight rows on
  both GPUs (2026-11-15), unrounded and with the BF16 store. Its `entry` arm calls the entry itself at every shape
  and row count and compares it the same way; under a rounding bracket the entry never takes the store, and the
  caller's own BF16 quantize after it runs, as for the grid.
  `ds4_gpu_q8_exact_rows_picks` names, per GPU, (K, outputs) and row count, the multi-token or the rows kernel only
  where that form ran at least 10% faster than the earlier choice (below) in every run of that test on that GPU:
  the M5 Ultra in the Studio's run of 2026-11-15 (at 57a1319), the M5 Max in both of the MacBook Pro's runs that day
  (at 21a63c2 and 03c2632), at Muse Spark's, GLM-5.3 Flash's (with its DFlash drafter's), V4's and V4.1's shapes.
  Where both cleared the bar and neither was more than 5% faster than the other in every run, two to four rows take
  the multi-token kernel and five to eight the rows kernel, so a shape changes kernel at most once (at 5120 -> 512
  on the M5 Max, seven rows keep the multi-token kernel, which also cleared the bar there); a row count
  where neither cleared it (`-`) and a shape where nothing did (4096 -> 256 on the M5 Ultra, 5120 -> 64 on both)
  keep the earlier choice; 4096 -> 256 on the M5 Max cleared it only at seven and eight rows (12.2% at the least).
  The multi-token kernel cleared the bar at two to four rows of nearly every shape (Muse Spark's attention gate,
  8192 -> 8192, on the M5 Ultra: 49.4, 58.6 and 65.4 us at two to four rows against the grid's 74.6, 98.9 and
  122.4); the rows kernel took over at four to eight rows, by GPU and shape, mostly where K is long (12288 to 20480
  inputs) or the output is a head or 8192 wide. A shape, a row count or a GPU the table does not name keeps the
  earlier choice: the rows kernel
  on a row of `ds4_gpu_q8_rows_wins`, the grid elsewhere; `DS4_METAL_DISABLE_Q8_EXACT_ROWS_TABLE=1` takes every
  call back to it, and `DS4_METAL_DISABLE_Q8_MV_TOK=1` does so where the table names the multi-token kernel. The
  process says on stderr once a shape which form it first took and whether the table chose it.
  `ds4_gpu_matmul_q8_0_decode_rows_exact_untabled_tensor` is the same entry without the measured table: at every
  row count it takes the earlier choice (the rows kernel on a row of `ds4_gpu_q8_rows_wins`, the grid elsewhere),
  as the entry did before the table; its caller is V4.1's batch under `DS4_METAL_V41_BATCH_ROWS_GRID`, which runs
  what it ran before.
- Qwen3.8's session batch projects a delta-net layer's qkv and gate (both Q8_0, 2,560 inputs) at two to eight rows
  in one dispatch on an M5 (`qwen4_batch_qkv_gate`; `DS4_METAL_QWEN4_QKV_GATE_JOIN=0` makes two calls, `=1` joins
  on any GPU; read once; 2026-11-13, M5 Ultra 79.1 us against 87.5 for the two at eight rows and 40.8 against 45.3
  at two, M5 Max 127.9 against 133.8 at eight and 67.4 against 75.9 at three; no other GPU timed):
  `ds4_gpu_qwen4_q8_pair_tensor`, the unrounded `kernel_core_q8_concat_tok<R>`, whose threadgroups run
  `kernel_mul_mv_q8_0_f32_tok_impl` with the multi-token call's simdgroup count, so each output is the separate
  call's. Where the pair refuses (an M3 Ultra past one row, a shape past 65,536 outputs) the two calls run.
- A verify window's qkv and gate (`qwen4_graph_linear`) take the same pair at two to four rows and, under the
  window's cap (`qwen4_window_rows`: a cap past four and the rows under it, where each separate call runs the
  multi-token kernel and not `ds4_gpu_qwen4_batch_mm_q8_tensor`), at five to eight, by default on an M5
  (`DS4_QWEN4_Q8_PAIR_ROWS8=0` makes the two calls, `=1` pairs on any GPU; read once; `ds4: Qwen3.8 delta-net qkv
  and gate run a window's five to eight rows as one Q8_0 dispatch` says the path ran). Before it the two calls ran
  inside `qwen4_mixed_bracket`, which at those rows changes nothing: the bracket is read only by the many-row
  matmul's half copy, and the two to eight row Q8_0 matvec never reaches it. On the Studio's encoder timeline of a
  7-row verify (2026-11-15) the two `kernel_mul_mv_q8_0_f32_tok7` dispatches overlapped and each lasted 248-277 us,
  where the kernel test timed the qkv one alone at 40.7 us; the timeline opens an encoder a dispatch, and the
  engine without it encodes the two into one serial encoder. `make test-core-q8-rows` with
  `QWEN4_PAIR_ROWS_TIME=1` times the engine's call, the two in order, each alone, the pair and the switch's choice
  at two to eight rows, with and without that encoding (tests/README.md).
- GLM-5.3 Flash's verify rows read a full-attention layer's norm once a weight format, not once a projection
  (2026-11-09). q_a and kv_a_mqa, both Q8_0, are one dispatch of the core's Q8_0 pair over rows
  (`ds4_gpu_matmul_q8_0_pair_rows_tensor`, the unrounded `kernel_core_q8_concat_tok<R>`): each threadgroup runs the
  multi-token matvec's own implementation on one of the two matrices, and the entry declines wherever a separate
  call would run another kernel (the eight-output form, `DS4_METAL_DISABLE_Q8_MV_TOK`, a shape the Q8_0 rows
  table takes, a rounded store wanted), so the bits are the two rows calls'. kv is projected where q_a was; nothing
  between the two sites writes the norm or kv's buffer. The indexer's key and pool-gate projections, both BF16 and
  both 128 outputs, are one dispatch of `kernel_core_mul_mv_bf16_f32_splitk_pair_t<R>`
  (`ds4_gpu_core_matmul_bf16_pair_rows`), entered only where each separate call takes the split-K kernel (two to
  eight rows, fewer outputs than the split-K bound, the weights and the rows on 16 bytes, neither BF16 matvec
  switch set). The four are two dispatches and not one: a dispatch has one threadgroup size, the Q8_0 matvec's is
  four simdgroups whose lanes stride a row's blocks and the BF16 split-K's is eight whose lanes stride eight
  weights, and either kernel run in the other's threadgroup is another order of sums. One-row decode runs the same
  two indexer projections through the core's one-row BF16 multi-matvec
  (`ds4_gpu_core_matmul_bf16_multi_decode_tensor`, as its KDA layers' small projections do); its q_a and kv were
  one dispatch already. The verify head takes the core argmax over rows (`ds4_gpu_core_argmax_rows_tensor`,
  `kernel_core_argmax_rows`, `core/core_rows.metal`) at four rows and more (`GLM53_VERIFY_ARGMAX_ROWS_MIN`): one
  dispatch, a threadgroup of 1,024 threads a row, under the one-row argmax's rule (a NaN skipped by its bits,
  nothing at or under -1.0e30 wins and such a row gives index 0, the lowest index among equal maxima). Under four
  rows the loop of the one-row argmax runs as before, two dispatches a row: the rows form costs about the same
  whatever the rows and the loop grows by the row, so a dispatch count alone does not choose it. On the M5 Max
  (2026-11-09) at 154,880 logits a row the rows form took 47.0 us at four rows against the loop's 51.1, and the
  same kernel at Qwen3.8's vocabulary read about 38 us at every count from one to four. The check times both at 2,
  4 and 8 rows, and the constant is read from that line on the GPU it is for.
  `ds4_gpu_rows_argmax_tensor` is not that rule: it starts from minus infinity and leaves a NaN to a float
  compare. Each is on unless its switch is `0`: `DS4_GLM53_VERIFY_ROWS_QKV`,
  `DS4_GLM53_VERIFY_ROWS_INDEXER_PAIR`, `DS4_GLM53_VERIFY_ROWS_ARGMAX`; decode's indexer pair is off under
  `DS4_METAL_DISABLE_GLM_DSA_INDEXER_KG_FUSE`. A layer under the stage profile keeps its separate dispatches, so
  the profile's stages stay what they name. The first use of each says so once (`ds4: glm53: the verify rows' q_a
  and kv projections run in one dispatch (verify rows qkv)`, `... indexer key and gate projections ... (verify rows
  indexer pair)`, `ds4: glm53: a decoded token's indexer key and gate projections run in one dispatch (DSA indexer
  KG fuse)`, `ds4: glm53: the verify head picks its rows' tokens in one dispatch at 4 rows and more (verify rows
  argmax)`).
  `tests/test_glm_ffn_rows --verify-fusions` (and `make test-glm-ffn-rows`) holds each to the dispatches it
  replaces bit for bit at Flash's shapes, outputs poisoned first, at every row count the pass takes: 4096 -> 1536
  with 512 and with 576, 4096 -> 128 twice at two to eight rows and at one, 154,880 logits a row at one to eight
  rows with ties in one thread's stride, across threads and across the one-row argmax's chunks, NaN, both
  infinities, both zeros and rows at and under the floor. Each line carries the count of differing values and
  both forms' time a call (the argmax's at 2, 4 and 8 rows), and a form is exact only on a GPU where its line
  reads zero.
- The pair/down batch entry masks a row's slots itself (`ds4_gpu_core_moe_pair_batch_tensor`, 2026-11-09). With
  `DS4_TP_EXPERT_SLOTS` on, every rank maps and owns every expert (`ds4_gpu_tp_decode_range`), so the slot mask
  alone splits a row's experts, and GLM-5.3 Flash's Q4_K verify rows reached the pair/down kernels without it
  (`glm_graph_routed_moe_batch_dispatch`; its one-row decode masks before its call, and the matvecs' batch entry
  masks inside): each rank ran all of a row's slots and the FFN gate summed them once a rank. The entry now masks
  its rows as the matvecs' batch entry does (`ds4_gpu_tp_slot_mask` with the pass's row count, each row by its own
  slots); a masked id is outside a tensor rank's ownership range, so the pair leaves its mid rows and the down
  skips the slot. A prefill-phase pass stays unmasked, its experts split by the prefill table. A masked id is for
  a tensor rank only: the Q4_K down (`core_moe_q4_K_down_simd_body`) tests ownership and nothing else, and one
  machine owns every id. The same test holds each rank's rows 1-8 under slots 5,3 to one machine's pass with the
  other rank's slots weighted zero, bit for bit, and the two ranks' sum to the whole.
- The core argmax over rows (`ds4_gpu_core_argmax_rows_tensor`, `kernel_core_argmax_rows`, `core/core_rows.metal`):
  one dispatch, a threadgroup of 1,024 threads a row, under the one-row argmax's rule
  (`ds4_gpu_core_argmax_tensor`: a NaN is skipped by its bits, nothing at or under -1.0e30 wins and such a row
  gives index 0, the lowest index wins among equal maxima, -0 equals +0), so each row's index is the one the two
  dispatches a row give. It takes no scratch: a row's threads reduce through their simdgroups inside the
  threadgroup. `ds4_gpu_rows_argmax_tensor` (`kernel_rows_argmax_f32`, V4's and V4.1's verify heads) is not that
  rule and does not stand in for it: it starts from -infinity, so a row whose maximum is at or under -1.0e30 gets
  that maximum's index where the core argmax gives 0, and it leaves a NaN to a float compare, which fast math does
  not define. A row costs its one threadgroup whatever the row count, so the form pays only from the row count a
  caller's own timing lines give ([ADDING_A_FAMILY.md](ADDING_A_FAMILY.md), "One threadgroup a row"): Qwen3.8's
  verify head, two to four rows, keeps the loop of one-row calls (`qwen4_graph_argmax_rows`).
- Under that cap the block indexer keeps its one- and two-row kernels for every row of the call:
  `ds4_gpu_core_indexer_block_scores_tensor` takes the matrix-form scores (`kernel_core_indexer_block_scores_mm`,
  another order of sums) only for more than two rows and more rows than the cap, and
  `ds4_gpu_core_indexer_topk_radix_tensor` keeps the tile prefilter up to the cap. Those kernels take a row from the
  grid position, the visible block count from the row's own position, and a block the row cannot see scores
  -3.0e38, which the top-k's keys read as zero behind every visible block, so a row's selection and its order are
  the one-row call's. With the GQA decode's per-row split count (`core_gqa_attn_row_splits`) and partials for a
  window chunk's eight rows (`attn_part`, 12,681,216 bytes a scratch at Qwen3.8's 24 heads of 256, where four rows
  took 6,340,608), Qwen3.8's verify attention runs three to eight rows as one block where it ran sub-blocks of two
  (`qwen4_graph_attention_tail`): the decode and merge once over the dense rows, and the block scores, top-k,
  selection, decode and merge once over the selected rows, wherever the block sits against 2,051 and the block
  boundaries. `DS4_QWEN4_ATTN_ROWS4=0` restores the sub-blocks at three and four rows (`ds4: Qwen3.8 verify
  attention runs its rows as one block on the one-row kernels`), `DS4_QWEN4_ATTN_ROWS8=0` at a window's five to
  eight (`ds4: Qwen3.8 verify attention runs a window's five to eight rows as one block on the one-row kernels`).
  A one-row call -- an odd window's last row, and each row of a pair across 2,051, which the core splits into a
  one-row dense call and a one-row selected call -- took `kernel_core_gqa_attn_decode_npt8_qh4` on an M5 Ultra; in
  the block those rows take `_npt8`, the same statements a head. The test runs its pairs with
  `DS4_QWEN4_ATTN_QUERY_GROUP=4` and its block with 12, so every one-row call meets the other grouping whatever
  the GPU.
  The top-k's tile prefilter goes by the call's block count (past 4,096 blocks), so a block straddling it filters
  rows a pair did not; the prefilter is a top-k in block order as the unfiltered kernel is, and the test checks
  the straddle.
- Qwen3.8's attention projections in one dispatch (`ds4_gpu_qwen4_q_multi_gemv_tensor`,
  `kernel_qwen4_q_multi_gemv` and `_tok2`-`_tok8`, the family's own): the first threadgroups run q's Q8_0 matvec
  as its own dispatch runs it (`kernel_mul_mv_q8_0_f32_impl` for one row, `kernel_mul_mv_q8_0_f32_tok_impl` for
  two to eight, two outputs a threadgroup, four simdgroups), the rest run the multi-gemv's body
  (`kernel_qwen4_multi_gemv`: `core_row_dot`, eight outputs a threadgroup, a row of tokens after another), so
  every output keeps the bits of the dispatch it came from. The entry refuses, and the two dispatches run, where
  q's own dispatch would not be that kernel: a q that is not Q8_0 or has a narrow copy, a simdgroup count other
  than four, more than 65,536 outputs, a rounded store wanted, and for two to eight rows the eight-output form,
  `DS4_METAL_DISABLE_Q8_MV_TOK` or a shape the Q8_0 rows table takes. `qwen4_graph_attention` joins at one to four
  rows, and at five to eight under a verify window's cap with `DS4_QWEN4_Q8_PAIR_ROWS8` (the qkv and gate pair's
  switch, above), where q's own call is the multi-token kernel too. The linear layers' Q8_0 pair
  (`ds4_gpu_qwen4_q8_pair_tensor`) does not cover it: the pair is two Q8_0 matvecs, and k, v and the indexer rows
  are `core_row_dot`'s bits (one simdgroup a row, four elements a lane a block), not the Q8_0 matvec's (four
  simdgroups over a row's blocks, eight elements a lane). `DS4_QWEN4_ATTN_Q_JOIN=0` runs q apart; `ds4: Qwen3.8
  attention projections run q in the k, v and indexer dispatch` says the path ran, and `... at a window's five to
  eight rows` that it ran there.
- Qwen3.8's MTP drafter stages and combines a step's rows in one dispatch each
  (`ds4_gpu_qwen4_mtp_stage_rows_tensor`, `ds4_gpu_qwen4_mtp_combine_rows_tensor`, the kernels its prime pass
  already ran): the stage is the one-row kernel's statements with the row from the grid, the combine one add a
  value. `DS4_QWEN4_MTP_STAGE_ROWS=0` restores the dispatch a row; `ds4: Qwen3.8 MTP drafter stages and combines
  its rows in one dispatch each`.
  `DS4_TEST_QWEN4_ROWS_FUSIONS=1 tests/test_qwen4_kernels` (and `make test-qwen4-kernels`) holds each of
  Qwen3.8's three to the dispatches it replaces bit for bit at Qwen3.8's shapes, outputs poisoned first: the
  projections at one to four rows (q of 12,288 and of a rank's 6,144 outputs), the drafter at one to four rows,
  the attention at three to eight rows (three and four under the verify's cap of four, five to eight under the
  window's eight) from dense positions, across the 32-key split boundary, through the 64-split cap and the
  dense-to-selected boundary to a context past the prefilter's threshold and straddling it. The same run holds the
  core argmax over rows to the one-row core argmax a row at Qwen3.8's vocabulary (one to eight rows of 248,320
  logits with ties in one thread's stride and across chunks, NaN, both infinities, both zeros and rows at and
  under the floor), a check of the core kernel and not of a Qwen3.8 path. Each line carries the count of differing
  values and both forms' time a call, and a form is exact only on a GPU where its line reads zero.
- The pipeline's cycle (`ds4_spec_pipeline_cycle`, 2026-10-25): where the drafter lives on a pipeline's head
  stage, the coordinator's cycle -- the token and the head stage's drafts through every stage as one verify
  span, the coordinator's own slice put back to the kept rows, the drafts kept for the next cycle, a plain step
  through the stages when there are none -- with each family's own parts behind its stage hooks
  (`ds4_family_ops.stage.spec_*`: whether a session takes part, whether it holds the predictor, its own judge, its
  commit, its draft; `ds4_distributed.c` reaches them through `ds4_session_stage_spec_*`). A sampled request's
  draws cross with the verify and the head stage judges the rows by the shared rule; a residual token the server
  takes runs as the next plain step. V4's and V4.1's DSpark and Qwen3.8's MTP run on it; GLM-5.3 Flash's DFlash drafts on
  its coordinator and keeps its own cycle under the same rules (`ds4_spec_block_rows`, `ds4_spec_block_takes`).
- A short convolution's history after n more rows from the history before them and the rows
  (`ds4_gpu_history_after_rows_tensor`, `core/ds4_core_rows.m`), with which a window that keeps fewer rows than it ran
  rebuilds its histories: two copies of rows, since every family's short convolution keeps rows oldest first.

- A drafter's head (`core/ds4_core_spec.c`, its matvecs `ds4_gpu_core_matvec_q8_0_weights_tensor` and
  `_q4_0_weights_tensor` on `kernel_core_mv_q4_0_f32`): a drafter scores only its argmax, so it reads a cheaper
  copy of the output head -- the whole head in Q4_0 (`ds4_draft_head_q4`), or the rows of a vocabulary subset
  mapped back to their ids (`DS4_DRAFT_VOCAB=<file>|base`: a file's ids, or every id
  below 65,536 and the named special tokens; Q4_0 unless `DS4_DRAFT_VOCAB_Q4=0`). The verify reads the model's own
  head, so only which drafts are proposed changes. Moved from Qwen3.8's folder (2026-10-18), where it had been written
  under Qwen's names. A drafter holds it as a `ds4_draft_head` (`ds4_draft_head_load`, `_free`): its rows, and its
  ids on the host and on the GPU, so `ds4_draft_head_argmax` scores the subset, takes the argmax and maps the row
  back to its token on the GPU (`ds4_gpu_core_index_map_tensor`) -- a draft chained there never waits for the host.
  Qwen3.8 builds at most one subset and one full Q4_0 fallback per loaded engine. Scalar, chained and wide drafts
  borrow those immutable buffers, and engine teardown releases them after GPU completion. Qwen checks build headroom
  after selecting distinct IDs, without copying gathered Q8_0 rows before Q4_0 conversion. Before scoring, tensor
  ranks agree once per binding on the first and chained heads, including their ordered subset IDs. When ranks
  build different copies, all score the mapped full vocabulary; draft tokens themselves need no extra exchange.
  GLM-5.3's MTP chain reads its own subset. V4's and V4.1's DSpark do not yet: they score a block of positions over
  the whole head in one matmul, and on Metal a kernel of their own adds each position's Markov bias
  (a row of `markov_w2` a token) and takes the
  argmax over the whole vocabulary (`ds4_gpu_dspark_draft_markov_tensor`, the core's since 2026-10-25:
  `core/core_dspark_draft.metal` and `core/ds4_core_dspark.m`, moved unchanged from V4's folder for V4.1's
  drafter; the CPU does it only with
  `DS4_DSPARK_CPU_MARKOV`). A subset there is the block's matmul over the subset's rows and that kernel over its
  ids; whether it pays is read from DSpark's draft time a cycle (`DS4_DSPARK_STATS`), measured before it is
  written.

Qwen3.8 and GLM-5.3 are on it, opt-in and on one machine, each with hooks over its own state only: Qwen3.8's MTP
saves the state before the window, keeps each row's delta-net inputs, and on a rejection puts the state back and
replays the kept rows' scan in place of a snapshot after every row (`models/qwen4/`); GLM-5.3's MTP chain verifies
with its own exact rows (it does not set the cap), rolls back to the kept rows and gives the MTP cache the kept
positions (`models/glm53/`). V4's and V4.1's DSpark keep their own cycle: their hooks (2026-10-18) sat in the
speculative entry ahead of DSpark's, took each request's first token and left DSpark's capture state wrong -- V4
Flash alone decoded far slower and wrote another text (2026-10-19) -- so they went, and DSpark joins the window only
when it is written into DSpark's own entry. Each family's tensor-parallel cycle keeps its own, as does GLM's DFlash;
Muse Spark's DFlash 2 drafts through the window. Measured on the Studio alone (2026-10-19, A B C C B A, the speed gate's prompts, the same text in
every arm): Qwen3.8's MTP 111.8 t/s against 102.7 on the window, GLM-5.3 Flash's MTP chain 69.1 against 61.3, both
at depth 3 (their drafts kept 0.27 and 0.69 of the time on these prompts), so neither default flips; the window's
deeper rows and copy drafts are for text whose drafts keep landing, which these prompts are not.
`make test-qwen4-kernels` holds the window's checks: rows 2-8 under the cap against one-row decode, the replay of
1-15 rows against decode, the histories rebuilt.

GLM-5.3's KDA layers leave their entry state where it is instead of saving it, by default on every path a verify
takes (`DS4_GLM53_ROLLBACK_SWAP=0` backs up instead; the rule is SPECULATIVE_DECODING.md's "GLM: putting a verify
block's state back"). Its own kernels, in `models/glm53/glm53_kda.metal`: `ds4_gpu_glm53_kda_window` runs a verify
block's KDA recurrence for up to eight rows as `kernel_glm53_kda_window_prepare` then
`kernel_glm53_kda_window_recurrence`, reading a layer's convolution window and recurrent state from their slots and
writing the states after the rows to spare slots, the preparation keeping the rows' raw inputs as it reads them, then
the prefill's gated output norm (`kernel_glm53_kda_prefill_output`, `_half`). Each row's statements, lanes and order
are the walk's (`kernel_glm53_kda_prefill_prepare`, `kernel_glm53_kda_prefill_recurrence`); only where the entry
history is read from and where the states go differ, and a tensor rank runs them over its slice of the heads as the
walk does. `ds4_gpu_glm53_kda_window_keep` runs the same two kernels over the kept rows, from the entry slots and the
kept inputs into the spares. Callers (`models/glm53/ds4_glm53.c`): `glm_dflash_kda_window`, the KDA recurrence of
each KDA layer a verify block runs (`glm53_graph_kda_attention_rows`: one machine, every tensor rank, the stage of a
two-stage pipeline with DFlash, each batched session's graph; SSD streaming and tiered layers never verify a block),
and `glm_dflash_kda_keep`, the keep of a rejection before the next draft (`glm_dflash_rollback`, reached from
`glm_dflash_keep` in the MTP chain, the window, DFlash and a stage's
commit). `make test-glm53-kda` holds them to the backup and re-run and to one-row decode steps, word for word, at
64 heads with two sessions on one set of row buffers and at tensor ranks' head slices.

## The rows form's expert exchange (2026-11-03)

A tensor world's prompt that runs by rank (each rank a run of the prompt's rows, the experts over every row) moves
the same three things on every family that has the form: each rank's expert input rows to the ranks that run
experts, each rank's experts over every rank's rows, and each rank's partials back to the rows' owner, summed in
rank order. Qwen3.8 and V4.1 each ran that exchange in their own file. `core/ds4_core_rows.c` runs it once:
`ds4_rows_ffn` sends every gather, runs the experts over the rows in the family's order, and sends each peer's
partials as soon as its rows are done; `ds4_rows_ffn_sum` waits for the partials and adds them. A family plugs in
`ds4_rows_ffn_ops`: its views of a rank's input rows and partials, its experts over a rank's rows, which ranks hold
prefill experts (a rank that holds none is sent no rows and returns no partials, Qwen3.8's `512,0`), the rows each
gate reports to the balance records, and optional steps around the gathers (V4.1 packs its rows to bf16 halves
before they go and unpacks a peer's on arrival, and runs its own rows' router and shared expert while the gathers
are in flight). Qwen3.8 takes the ranks in order or the peers first (`DS4_QWEN4_TP_ROWS_OWN_FIRST`). V4.1 takes
the peers first; `DS4_V41_TP_ROWS_SPLIT_EXPERTS=0` takes one pass (`one_pass`): every gather waited for, its
experts once over all rows, the partials after. The two gave other bits until a peer's partials stopped landing in
an alias of the experts' scratch, and give the same bits since (2026-11-04). A peers-first rank that reaches the mix
gate before its peer idles there with its own rows' experts still to run (at rows 49,15 on the ds41f-q2 pair the
MacBook Pro waited 20.5 ms a layer at the mix gate, and the layer took 148.6 ms where the ranks were busy 111.4 and
119.6 ms, 2026-11-09), so `DS4_TP_ROWS_IDLE_OWN_FIRST=<ms>` has a rank that waited at least that long at the mix
gates of the last by-rank layer it ran (`ds4_gpu_tp_rows_last_mix_wait`) run its own rows' experts before it waits
for the peers' rows on the next: the same kernels over the same rows in another order, each rank deciding alone from
its own waits. Unset, the order is the family's; the one pass and the rank order never change, and a prompt's
`ds4-tp: rows by rank:` line counts the layers a rank took that way. A gate that would carry nothing either way (a rank
with no rows and no experts, as V4.1's from layer 20 with `384,0`) is not kicked, the same test on both sides, and
the sum skips it. A rank with no experts keeps its own partial in the sum when the family's partial carries other work
(`own_partial_without_experts`: Qwen3.8's carries its shared expert), and leaves it out when it does not (V4.1 adds
its shared expert apart). A family whose partials are not f32 gives their element size and its own add
(`partial_elem_bytes`, `partial_add`): Muse Spark's are int64 and its add is the exact one, so its combine is the
single machine's whatever the split. DeepSeek V4 prefills a tensor world by heads and has no rows form. Muse Spark's
rows form (`DS4_MUSE_TP_ROW_SPLIT=1`) sends each expert-holding rank its rows' pre-expert norm output, selections
and weights, routed once on the owner. GLM-5.3 prefills in halves by default; its rows form
(`DS4_GLM_TP_ROW_SPLIT=1`) runs on this runtime (the table, the peer gate, the trail and the expert exchange in the
peers-first order), with its own DSA cache exchange and indexer tail block.

A prompt's prefill that follows the ranks (`DS4_TP_PREFILL_FOLLOW=1`, the rule and its reasons in
`DISTRIBUTED.md`) is the core's too: the per-chunk figures are the gate thread's (`ds4_gpu_tp_rows_chunk_take`,
`core/ds4_core_tp.m`), the rule is `core/ds4_core_rows_follow.c` (integers only, no engine or GPU beneath it, so
`make test-rows-follow` links it alone), and the carry, the plan a chunk runs with and the plan's check are
`ds4_rows_follow_chunk` and `ds4_rows_follow_plan` in `core/ds4_core_rows.c`. A family gives its floors
(`ds4_rows_follow_family`) where its chunk begins and passes the plan to its table; the expert kernels take a
rank's planned range from `ds4_gpu_tp_set_prefill_expert_plan` and bind the window the launch's tables gave it.
A family that masks a rank's experts itself asks `ds4_rows_follow_experts` for the planned range instead. Its
callers are V4.1 (`ds41_tp_agree_pass_cap`, `ds41_rows_table`), GLM-5.3 Flash's rows form
(`glm_graph_forward_indexed_tokens`, `glm_tp_rows_table`) and Qwen3.8's (`qwen4_family_prefill`,
`qwen4_graph_tp_rows_table`).

A decode split that follows the ranks (`DS4_TP_DECODE_FOLLOW=1`, the rule and its reasons in `DISTRIBUTED.md`,
"Decode follows the ranks") is the core's as well: the windowed figure is the gate thread's
(`ds4_gpu_tp_decode_window_note`, `ds4_gpu_tp_decode_figure`, `core/ds4_core_tp.m`), the rule and the tables'
check are `core/ds4_core_decode_follow.c` (integers only, nothing beneath it, so `make test-decode-follow` links
it alone), the frames are `ds4_tp.c`'s, and the leader's decision, the tables in force and the session list are
`ds4.c`'s (`ds4_engine_tp_before_pass`, `ds4_engine_tp_split_apply`, `ds4_tp_decode_heads`). The expert kernels
take a rank's decode range from `ds4_gpu_tp_set_decode_expert_plan` and bind the window the launch's tables gave
it; a family that masks a rank's experts itself asks `ds4_tp_decode_experts`. V4.1 moves its experts and its
heads, GLM-5.3, Qwen3.8 and DeepSeek V4 their experts.

A layer whose state runs across rows (GLM-5.3's KDA, Qwen3.8's delta net) chains it through the core too:
`ds4_rows_chain_receive` posts the receive from the rank before (none on rank 0), and `ds4_rows_chain_send` sends
the state this rank ends on to the rank after and the last rank's final state back to every other rank, each
trailing gate pushed on the family's trail with the family's kind. The family chooses only where the two calls sit:
the receive before its projections, the send right after its recurrence and before its output projection.

A position-indexed cache that each rank fills only for its own rows of a chunk reaches the rank that reads it
through `ds4_rows_gather`: every rank sends its rows of the tensor at their own offsets and the receiving rank (one,
or every rank) takes them in at the same offsets, one hand-off gate a pair. A drafter's prime is the use: a rows-form
chunk leaves each rank with only its own rows' last hidden states, so each rank primes its rows into its own draft
cache and the ranks that read the cache gather the rest; the row the chunk carries into the next (the prompt's last,
which has no next token yet) sits on every rank after the chunk's end hand-off. GLM-5.3 primes its MTP layer's
compact KV this way on every rank, since every rank runs the MTP chain and each must keep the drafts the others do
(a worker left unprimed kept a different count and ended the request: "the worker kept 1 tokens of the GLM MTP chain
cycle, this rank 2"); before it, a chunk by rows left the MTP unprimed everywhere and the pair accepted fewer drafts
after it (8K, 2026-11-09: 50 of 78 steps against 59 of 69 after the halves, the step's time the same). The draft
layer's opt-in indexer (`DS4_GLM_MTP_DRAFT_TOPK`) carries a partial pool across rows, so a chunk by rows does not
prime it on any rank and a line says so.

## Staggered prompt segments (2026-10-19)

A prompt chunk's rows can run as segments on command queues of their own (`core/ds4_core_segments.c`, opt-in with
`DS4_PREFILL_SEGMENTS`), so one segment's mixer runs beside the other's experts. The core cuts the rows (every
boundary on a 32-row tile) and drives the order: layer by layer, segment by segment, each segment's work before the
mixer, the mixer, the work after; segment k + 1 waits for segment k's signal of the layer before its mixer, or before
its earlier work on a layer that reads the segment before (a convolution's history). The runtime (`ds4_metal.m`,
`ds4_gpu_segments_*`) keeps segment 0 in the engine's open batch, gives each later segment a queue that carries the
engine's residency sets when the engine's own queue does, orders them with one event a segment (a signal lands after the buffer's earlier commands, a
wait holds its later passes across queues), commits producers before consumers, and joins the segments back into the
engine's batch at the end. A family plugs in the views and scratch a segment works in and its layer's three parts:
Qwen3.8 has them; GLM-5.3 and V4/V4.1 wait for a prefill chunk large enough to gain (PERFORMANCE.md, item 4).

A tensor world's prompt does not run segments to hide its gates. Two command queues' buffers did not run side by
side on either Mac's GPU: under a Metal System Trace of Qwen3.8 with two segments they alternated encoder by encoder,
0.46-0.75 µs apart, and the segments cost the Studio alone 5.4% a layer (2026-11-09). On the pair the most a perfect
overlap could take is a layer's waits and transfers: V4.1 Q2 at 8K computed 97.4 ms a layer on one rank and 100.5 on
the other in a ~113 ms layer, at most 11%, about 6% after the segments' own cost. Releasing every gate without its
exchange (`DS4_TP_GATE_NOOP=1`) is no ceiling for such a bound: the wrong rows it leaves change a data-dependent
family's own work (V4.1's work before its hand-offs went from 39.3 to 76.6 ms a layer).

## Held rounds (2026-11-01)

A family's next verify can be encoded while its drafter's command buffer runs and committed once the host has its
tokens (PERFORMANCE.md, item 1). The runtime (`core/ds4_core_held.m`): `ds4_gpu_held_begin` opens the encode on an empty
batch; while it is open every host write, read or pointer into a tensor, every commit, flush, wait and a second held
round is refused, and a refusal makes the round one that is not kept; `ds4_gpu_held_end` takes the command buffer out of
the engine's batch uncommitted, with the transient buffers made while it was encoded; `ds4_gpu_held_commit` commits it
behind whatever the engine committed before, `ds4_gpu_held_drop` releases it unrun. `ds4_gpu_engine_commits` counts the
engine's commits. The record (`ds4_spec_held_*`, `core/ds4_core_spec.c`) encodes on a copy of the family's host state:
it keeps the state as it was and as the encode left it, the owner, the position, the rows and the expected first
token; `ds4_spec_held_take` installs the encode's state only when all of them match and no commit came between,
otherwise it drops the round, so a dropped round leaves neither GPU nor host state. A family plugs in its verify's
encode with the host's inputs left to a staging step it runs after the take; the record's counts are printed when
a session is released (`ds4_spec_held_print`: taken, refused, dropped and why). Qwen3.8 has it,
opt-in (`DS4_QWEN4_HELD_ROUND=1`: not measured faster, PERFORMANCE.md); its n-gram rows are read from disk by tokens the host only knows after the
drafter, so a round cannot run further ahead than its encode. GLM-5.3's MTP chain has it opt-in (`DS4_GLM_HELD_ROUND=1`; not measured faster, PERFORMANCE.md):
the held verify is its forward without the four-layer flushes and its head pass in the same command buffer, staged
by the token upload alone. Its round could run further ahead, its tokens being on the GPU (the head's argmax and
the chain's slots), but a round committed before the host reads the drafts runs whether or not generation goes on
and moves the KDA state and the compact cache past the serial loop's; that is not taken. V4.1's DSpark window has it
opt-in (`DS4_V41_HELD_ROUND=1`; not measured faster, PERFORMANCE.md): the drafter's command buffer is committed, the next verify's window saves, rows and argmax
are encoded for 1 + the drafter's asked count (a round where the drafter produced fewer is dropped), and the take
stages the Engram hashes and rows, the rows' initial mix weights and the token buffer. Its verify embeds the rows
from that token buffer (`ds4_gpu_embed_tokens_hc_tensor`) where the serial verify embeds one token at a time, the
same bits (`test-deepseek41-metal --held-embed`). Its DSpark state is outside the graph struct and the encode moves
it in place (the captured feature positions, the window's save count), so the record keeps two more regions
(`ds4_spec_held_also`): each is restored after the encode, compared at the take and installed with it. A commit
point (`ds4_gpu_commit_point`, a split that may commit) passes inside a held encode without committing. `make
test-core-spec-held` checks the core.

## Qwen3.8's GPU round (2026-11-15)

Qwen3.8's shipped cycle (one draft, a second while seven of the last eight first drafts landed, a verify of two or
three rows) runs its drafts and its verify with one host wait a cycle; it is the default and `DS4_QWEN4_ROUND=0`
turns it off (`ds4_session_qwen4_spec_cycle_base`, `models/qwen4/ds4_qwen4.c`). It is the default because it measured
faster with the texts equal: the Studio alone (Apple M5 Ultra), 2026-11-15, 8K prompts, three trials, +1.9% prose and
+2.3% code, every trial up. At the end of a cycle the host encodes the next
cycle's draft step and, when the depth asks for it, the chained step; both write their ids into the graph's round
token buffer (`round_tok`: the next cycle's first token, the draft, the chained draft, then a word the n-gram
lookup flags), and the drafter's command buffer is committed without a wait (`ds4_gpu_end_commands_overlapped`), so
any other host read or write of a tensor waits for it first. The next cycle's verify stages nothing from the host
but its positions (`qwen4_graph_stage_round`): its rows' embeddings are gathered by id from that buffer
(`ds4_gpu_embed_tokens_hc_bf16_tensor`, the prefill's gather: a BF16 row widened as `qwen4_ref_row` widens it,
copied to each stream as the host copies it), their n-gram rows come from `kernel_qwen4_ple_rows`, and their
positions are copied on the GPU from a staging buffer, because the chained step reads the position the next verify
writes and must read it before that write as it does in the cycle without the round. The verify, its head and its
rows' argmax are the cycle's own; the host then reads the picks and the drafts once, steps its n-gram history over
the cycle's tokens (`qwen4_ple_step`, with the snapshots' copies) and runs the cycle's accept and rollback.

`kernel_qwen4_ple_rows` (`models/qwen4/qwen4.metal`, `ds4_gpu_qwen4_ple_rows_tensor`, `layer: own:`): a threadgroup a
row and n-gram head hashes the row's n-gram as `qwen4_ple_step` does (the history before the round from the host,
the round's earlier tokens from the buffer, the cut at the end-of-sequence id, the 64-bit multiply, xor and modulo)
and widens that id's BF16 table row into the per-layer embedding rows in `qwen4_ngram_read`'s order; a non-finite
row sets the flag word, which the host turns into the read's failure. It reads the n-gram table through the table's
own mapping (`m->ngram_map`, which exists only when the table fits the page cache, `ds4_disk_table_mode_for`),
registered once as a weight view (`ds4_gpu_add_weight_map`, one view of the whole table) and added to the weights'
residency set with its residency requested (`ds4_gpu_keep_weight_map_resident`), because a buffer bound but in no
residency set is made resident after each commit of a command buffer that binds it (Apple, "Simplifying GPU
resource management with residency sets"). Its one caller is the round's staging. `make test-qwen4-ngram-gpu` holds
it word for word against the host's hash and read; `make test-qwen4-round` holds drafted runs with the round against
runs with `DS4_QWEN4_ROUND=0`.

A draft left on the GPU is marked in the session (`glm_mtp_draft == QWEN4_DRAFT_ON_GPU`). A path that reads a
draft's value and is not the round reads it first (`qwen4_round_settle`, a wait and a read): a cycle the round
declines, the four-row cycle and its third draft, the session batch. A plain step, a prefill or a rewind after a
round waits for the drafter at its first `ds4_gpu_tensor_write` or `ds4_gpu_tensor_read`, as both wait while a
command buffer committed that way runs.

**What the table costs, and the rule that it never costs a session.** Where the round will keep the table resident
(one machine, the drafter on, Metal with a weights residency set, the table mapped because the weights and the table
fit 70% of the RAM, and none of the switches that make the round decline; `qwen4_round_engine_declines` is the one
check both the price and the declines read), the table is part of what the launch holds: the engine's memory guard
counts it in the resident model (`gpu_table_bytes`, the family's `memory.gpu_table_bytes`, the page-rounded table)
and the `memory: ... planned` line names it inside `resident model`. The table is kept only when every session the
launch asks for fits beside it, under the memory ceiling and under the working set less 2 GiB
(`ds4_gpu_resident_limit`, the same limit the keep check reads). Where the asked sessions do not all fit beside it,
the table is left out, the launch gets the sessions it would have had without the round, and the round declines by
name ("the n-gram table does not fit beside the launch's N sessions under the memory ceiling"), because a second
conversation's live state is worth more to an operator than the round's few percent. The planner follows the same
rule in a one-machine plan's cost (alone, or as Co-Prefill's leader): it reads the same `extraEnv` switches the engine
reads, a name given twice by its first value as the engine's `getenv` sees it, and holds the total under the ceiling
and under the wired limit, or the Metal working set the supervisor publishes (`workingSetBytes`) where none is set,
less 2 GiB, so `sessionsFit` and the guard agree (docs/CONSOLE.md). The keep check
(`ds4_gpu_keep_weight_map_resident`) counts the weights' set, the table and the larger of the session set and the
launch's planned sessions (`launch_session_bytes`, every seated session's cache and buffers), because the server
seats its sessions at startup but a session's later buffers (the depth-3 snapshots, the verify rows) are allocated
after the table is kept. It registers the view only when that fits, so a refused table leaves no view; a process
without a weights residency set refuses it.

**Exact sampling's start snapshot in a round.** A request with positive payload temperature can need
the cycle-start snapshot even while its sampler temporarily uses argmax for tool syntax. A greedy
request does not need that snapshot, whether it runs alone or in the decode queue. In a round the
snapshot's copies (`qwen4_graph_state_save0_stream`) and the copy of the pending logit
row (`qwen4_session_snap0_logits_stream`, into `snap0_logits`, read back only by a rewind) go into the verify's own
command buffer instead of a command buffer of their own that the host waited for, so a round waits once, at its
verify's end. Two things still wait: with batched sessions the shared workspace waits for the work committed before
another session takes it (`qwen4_graph_claim_shared`, as before), and a cycle without a round takes the snapshot as
before.

**Each path the cycle runs, and why the round runs there or declines** (a decline is named once on stderr and the
cycle then runs as before):
- A sampled request runs as a round. Its verify reads its rows' logits on the host as before
  (`qwen4_graph_round_verify` takes the host rows), exact sampling's start snapshot is taken before the verify as
  before, and the drafts are the same tokens, so the draws, the acceptances and the replacements are the same for the
  same seed.
- After an image prompt the round runs: decode rows are never image rows, and their positions carry the image's
  offset in `mrope_delta`, which the round's staging reads as the host's staging does. It declines only when an image
  span covers the verify rows, which no decode does.
- A tensor-parallel rank. Each rank runs the PLE layer and needs the table mapped on its own GPU, and the engine maps
  it only where the whole file's weights and the table fit 70% of that machine's RAM: on the MacBook Pro (128 GiB)
  that is 165.1 GiB against 89.6 (its own line, 2026-11-03), so a pair with it never has the table on both ranks. A
  world whose ranks all map it would also need the leader's verdict to carry drafts the host has not read.
- A pipeline stage. The drafter runs on the last stage and the verify's embeddings on the first, so every cycle's
  drafts cross machines through the hosts; a round cannot span machines.
- Opt-in switches the app never sets: the verify window (`DS4_SPEC_WINDOW`), the four-row cycle
  (`DS4_QWEN4_COPY_SPEC`, `DS4_QWEN4_MTP_DEPTH=4`), held rounds (`DS4_QWEN4_HELD_ROUND=1`), drafts read on the host
  (`DS4_QWEN4_MTP_GPU_CHAIN=0`, `DS4_QWEN4_MTP_GPU_ARGMAX=0`) and the host's row selection
  (`DS4_QWEN4_CPU_VERIFY_SELECT`, `DS4_QWEN4_CPU_SAMPLE_SELECT`, a backend other than Metal).
- The model and the machine: token embeddings other than BF16, no drafter buffers, and an n-gram table that is not
  mapped, not kept resident or not readable by the GPU (read from a leader, wider than a head's share of the
  embedding, or holding fewer rows than the hash addresses).

SSD streaming is not a decline: Qwen3.8 refuses it at load (`qwen4_family_check`). A prompt-row dump is not one
either: it is set only while a prefill runs.

## The position-taking kernels still in family folders (2026-10-19)

GPU-side rounds (PERFORMANCE.md, item 1) change every entry point that takes a position: on 2026-10-19 53 did, all as a host
value. 29 were the core's. The other 24 carried a family's name, and the earlier audit, which read the kernels two
families ran in a timeline, did not reach them; attention, the KV cache, rope and the indexer are on this layer's
list, so each was read against the core's operation. Three kinds:

- **A family's name on the core's kernel: a rename (the wrapper moves into the core, no arithmetic).** Done for
  the FP8 store (`ds4_gpu_core_qkv_rms_norm_kv_rope_fp8_store_tensor`), the indexer's batch scores (one
  `ds4_gpu_core_indexer_scores_batch_tensor`, pooled or not) and the rope over a span of each head
  (`ds4_gpu_core_rope_span_tensor`, GLM's two ropes); V4's rows wrapper is a stub behind a flag Apple builds set
  false, and GLM's three flash wrappers stage GLM's own cache in front of the core's flash kernel, so they stay
  GLM's and their position goes to that kernel. Read when classified:
  `ds4_gpu_dsv4_qkv_rms_norm_kv_rope_fp8_store_tensor` (dispatches `kernel_core_qkv_rms_norm_kv_rope_fp8_store_f32`)
  and `ds4_gpu_dsv4_qkv_rms_norm_rows_kv_rope_tensor`; `ds4_gpu_glm53_indexer_scores_batch_tensor` and
  `ds4_gpu_glm_indexer_scores_batch_tensor` (`ds4_gpu_core_indexer_scores_batch_grouped_tensor`);
  `ds4_gpu_glm_rope_tail_tensor` and `ds4_gpu_glm_indexer_rope_tail_tensor` (`kernel_core_rope_tail_f32_inplace_pair_affine`);
  `ds4_gpu_glm_attention_flash_tensor` and `_flash_staged_tensor` (the core's `kernel_flash_attn_ext_f16_dk256_dv256`
  after GLM's staging copy); `ds4_gpu_glm_attention_dense_compact_lora_causal_tensor` (the core's flash prefill
  encoder). Nine.
- **The same operation as the core's or another family's, by shape, format or epilogue: a move, then one kernel.**
  Qwen3.8's indexer scores (`ds4_gpu_qwen4_idx_score_tensor`: four heads and an unweighted sum of relu'd heads over
  half pooled keys, where the core's takes 32 heads, each weighted and scaled); the selection that turns chosen
  blocks into tokens, written three times (`ds4_gpu_qwen4_idx_expand_tensor`,
  `ds4_gpu_glm53_expand_pool_selection_tensor`, `ds4_gpu_glm_fill_selected_range_batch_tensor`); Qwen3.8's decode
  attention (`ds4_gpu_qwen4_attn_decode_tensor`, grouped heads over a half cache, a dense prefix and the selected
  blocks); Qwen3.8's attention prep (`ds4_gpu_qwen4_attn_prep_tensor`: the q and k norms, the gate's split, the
  multimodal rope, the half cache's store, the indexer's query and key -- norms, rope and the KV store, all this
  layer's); GLM's full attention over its expanded cache (`ds4_gpu_glm_attention_full_tensor`); the indexer key's
  norm and store (`ds4_gpu_glm_store_indexer_k_tensor`, a LayerNorm where Qwen3.8's prep stores its own). Eight,
  each its own landing that carries its score. Done for the expansion: GLM-5.3's and Qwen3.8's are one kernel,
  `kernel_core_expand_block_selection` (GLM-5.3's pooled width through `ds4_gpu_core_expand_pool_selection_tensor`,
  Qwen3.8's rows and count through `ds4_gpu_core_expand_block_selection_tensor`, and its decode batch's rows kernel
  runs the core's row); GLM's range fill had no caller and went. Moved for Qwen3.8's block scores
  (`ds4_gpu_core_indexer_block_scores_tensor`: the scalar, vector and matrix-unit scorers; its decode batch's rows
  kernel runs the vector scorer's row); they are not yet the core's weighted indexer scores. Moved for Qwen3.8's
  attention prep (`ds4_gpu_core_attn_prep_tensor`, which takes the caller's rotary table; Qwen3.8's wrapper puts
  its YaRN table, now the core's `ds4_core_rope_override`, in front, and its rows kernel and block keys run the
  core's slot and rope). Moved for Qwen3.8's decode attention (`ds4_gpu_core_gqa_attn_tensor` and
  `core/core_gqa_attention.metal`: the decode tile, its query-grouped form, the split merges and the prefill's
  simdgroup and tensor-unit kernels; Qwen3.8's wrapper passes its tensor-parallel kv window, and its decode batch's
  rows kernels run the core's tile, split rule and merge). Moved for GLM's full attention over its position-major
  cache (`ds4_gpu_core_attention_full_tensor`, with GLM's dense-cache store and four-wide load now the core's
  `core_cache_store_f32_or_f16` and `core_cache_load4_f32_or_f16`) and its indexer key's LayerNorm, rope and store
  (`ds4_gpu_core_indexer_key_store_tensor`). All eight are in the core, and Qwen3.8's radix top-k
  (`ds4_gpu_core_indexer_topk_radix_tensor`, exact, with a form prefiltered by tile maxima) sits beside the core's
  argsort top-k. Two operations keep two forms there, each for its reason. The indexer's scores are the same sum of
  relu'd dots, the core's weighted form tuned for 32 heads (a lane a head) and Qwen3.8's for four heads over pooled
  block keys (scalar, vector with the tile maxima the prefiltered top-k reads, and matrix-unit); at four heads the
  core's form is its generic kernel. `QWEN4_BENCH=1` in `test_qwen4_kernels` checks the two agree (worst relative
  difference 1.35e-4 over 2,097,016 scores) and times them at Qwen3.8's shapes over 65,536 blocks (M5 Max, 2026-10-19):
  55.7 against 255.2 us at one token, 214.7 against 7,535 us at 32, 5.7 against 239 ms at 1,024 -- so Qwen3.8 keeps
  its forms, the core's for 32 heads beside them. Qwen3.8's gathered GQA attention over its
  position-major cache cannot run on the core's flash kernels, which read head-major caches, scan the whole cache
  under a mask where Qwen3.8's reads only the tokens its indexer chose, and have no decode instance at head dim 256.
- **The family's own math or cache format: tagged `layer: own:`.** V4's compressor row
  (`ds4_gpu_dsv4_comp_row_finalize_tensor`); GLM-5.3's pooled indexer keys with its compressor's positions
  (`ds4_gpu_glm53_indexer_pool_update_tensor`); GLM's compact latent cache (`ds4_gpu_glm_build_kv_cache_tensor`,
  `_flash_tensor`, `ds4_gpu_glm_store_compact_kv_tensor`, `ds4_gpu_glm_qkv_norm_store_compact_kv_tensor`) and the
  low-rank attention over it (`ds4_gpu_glm_attention_indexed_batch_lora_causal_tensor`). Seven.

V4's compressor's other entry points (`ds4_gpu_compressor_*`, in V4's own folder) are V4's code under generic names.

## The two-slot read-ahead (2026-11-21)

layer: shared: a Co-Prefill helper is handed the next piece's tokens with the current piece's, and starts reading
the next piece's table rows from disk while its GPU runs the current one. Qwen3.8 kept the two reads by hand (two
slots keyed by the position each read is for: a new read takes the slot that does not hold the current piece's,
and a step takes only the slot for its own position, so the read for the next piece outlives the current step).
That bookkeeping moved bit for bit into `core/ds4_core_disk_rows.c`, beside `ds4_rows_ahead_*`, as
`ds4_rows_ahead_pair_bind`, `_claim`, `_arm`, `_take` and `_join`: the same slot choice, the same joins in the
same order, the same cancel points (each reader still checks `ds4_rows_ahead_cancelled` between its reads), so
Qwen3.8 reads the same rows in the same order. What a slot reads stays the family's (its job, its ids, its
decode). Family by family:

- **Qwen3.8**: uses it for its n-gram rows (the move above).
- **HY4-Flash**: uses it for its Engram rows; its reader checks for cancel between tables.
- **DeepSeek V4.1 Flash**: does not; it starts its next chunk's Engram read inside the current step with one job
  (`g->engram_read`), so it never holds two reads keyed by position.
- **GLM-5.3 Flash**: does not; it reads no table ahead (no Engram or n-gram rows; `ds4/models/glm53` calls no
  `ds4_rows_ahead_*`).
- **Muse Spark**: does not; it reads no table ahead.
- **DeepSeek V4 Flash**: does not; its own graph reads no table ahead (the Engram weights its folder binds are
  V4.1's, read by V4.1's single-job read).

## What is left

A family that runs an operation in a kernel of its own, beside the shared one, switches onto the shared one -- or
keeps its own with the measurement or the math that says why (CONTRIBUTING.md, "A shared operation lives in the shared GPU
layer"). Where each stands, every item settled at the end of the phase:

1. GLM-5.3's rotary (its attention's tail and its indexer's leading span) runs on the shared rope tail's affine
   in-place kernel; its own kernel computed the same bits in every case compared (60: 1 to 2,048 tokens, positions
   up to 131,071, plain and YaRN) and is gone.
2. DeepSeek V4.1 keeps its rotary (`kernel_dsv41_rope`): its released graph takes the frequencies from a table,
   uses precise sine and cosine and rounds both outputs to bfloat, which the shared rope tail (fast trigonometry, no
   rounding) does not -- an operation of that architecture's own.
3. Qwen3.8 keeps its hyper-connections (`kernel_qwen4_hc_norm`, `kernel_qwen4_hc_gate_mix`): a gate mix and its norm,
   not DeepSeek's Sinkhorn split, weighted sums and expand that the shared ones are.
4. The KV caches stay each family's: their formats differ (FP8 with E8M0 or E4M3 scales, compressed rows, f16).
5. DeepSeek V4's and V4.1's prefill experts already run the shared expert matrix kernels (`kernel_mul_mm_id_*`);
   moving them onto the routed tiles Qwen3.8 and GLM-5.3 use is speed work, measured as such.
   `DS4_METAL_TILE_EXPERTS` puts them on the tiles (`ds4_gpu_core_moe_mm_tensor`; one machine or a pipeline stage,
   the matrix kernels wherever the tiles decline), and the engine says so in its log. V4 Flash's are there by default
   (measured on the Studio alone, 2026-10-18: 8K prefill 1,448-1,452 against 1,257-1,267 t/s warm, the v4-long8
   fixture 0.32815 against 0.33119; `DS4_METAL_TILE_EXPERTS=0` keeps the matrix kernels), and so are V4.1's (8K
   554-565 against 404-406 t/s on its pipeline, 2026-10-18).
6. The routed-expert step's one-token and few-row forms are three kernel families, all now in the core:
   - the expert matvecs (`kernel_mul_mv_id_*`, `core/core_moe_vec.metal`, behind `ds4_gpu_routed_moe_one_tensor` and
     `ds4_gpu_routed_moe_batch_tensor`), which DeepSeek V4 and V4.1 and GLM-5.3's IQ2_XXS file run, and the
     tensor world's fused id pair+sum6 decode route beside them (`kernel_mul_mv_id_iq2_xxs/q4_K/mxfp4_pair_swiglu_f32`
     with their `sum6` downs, and Q2_K's `kernel_mul_mv_id_q2_K_pair_swiglu_f32`, the same producer with the Q2_K
     dequant the pair/down kernels already run): an expert a rank does not own writes nothing, so the ranks' partials
     add to the world-one answer;
   - the pair/down kernels for K-quant experts (`kernel_core_moe_q2_K/q4_K/q5_K/q6_K_*`, `core/core_moe_pair.metal`,
     behind `ds4_gpu_core_moe_pair_one_tensor` and `ds4_gpu_core_moe_pair_batch_tensor` in `core/ds4_core_moe_pair.m`:
     one to four rows a token, address-table, masked, SIMD and token-major forms), GLM-5.3's own until they moved
     here unchanged, which its Q2_K and Q4_K files run in decode and in the verify rows;
   - the dev2 matvecs (`kernel_core_moe_mv_*`, `core/core_moe_mv.metal`, behind `ds4_gpu_core_moe_mv_mid/down_tensor`
     and their grouped and direct forms), oMLX dev2's expert kernel as Qwen3.8 took it, which Qwen3.8 runs.

   Which one a layer takes was decided by format and rows (2026-10-18). Through the app (the Studio alone, DFlash and
   MTP off, A B B A): GLM-5.3 Flash (Q4_K) decoded at 73.5 t/s on the pair/down kernels and 67.4 on the matvecs, and
   prefilled 8K at 1,788-1,825 t/s on its tiles and 1,312-1,342 on the matrix kernels; the full GLM-5.3 (Q2_K, its
   pipeline) decoded at 19.5-19.7 t/s on the pair/down kernels and 24.9-25.0 on the matvecs, and prefilled at
   329-331 t/s on its tiles and 227-229 on the matrix kernels; DeepSeek V4 Flash's 1K text was the same on the tiles
   as on the matrix kernels. On the M5 Ultra kernel against kernel (`bench_moe3`, random weights, each step's median
   over passes in the order a b c c b a): one token, Q4_K pair/down 1.02x (GLM-5.3 Flash), 1.05x (V4's Q4 layers),
   1.08x (V4.1) of the matvecs, Q2_K 0.92x; GLM-5.3 Flash's verify rows 0.98x, 1.02x, 1.02x, 0.89x at 2, 4, 8, 16;
   the full GLM-5.3's Q2_K rows 0.53x at 4 and 0.51x at 16; V4.1's 1.04x at 4 and 0.91x at 16; the dev2 matvecs
   0.57-0.83x everywhere but Qwen3.8's shape. On the M5 Max (the same bench): at one token the pair/down kernels were
   1-4% ahead of the matvecs at Q4_K (GLM-5.3 Flash's, V4's Q4 layers' and V4.1's shapes) and the matvecs 8% ahead at
   Q2_K (the full GLM-5.3's); the dev2 matvecs ran at 0.54-0.82x of the matvecs everywhere but Qwen3.8's own shape
   (640 wide, an MXFP4 down), which only they take. In GLM-5.3 Flash's verify rows the matvecs led from two to eight
   rows (pair/down 0.77-0.98x, with rows sharing experts or not) and the pair/down kernels at sixteen (about 1.1x by
   the medians, the passes spread up to 40%). The Ultra's figures decide with the Max's; where the answer differs by
   format or by rows, the shared step picks by both, and every family with the format takes it, each switch a landing
   with its score. GLM-5.3's Q2_K layers decode and verify on the matvecs by default since it was scored (the full
   GLM-5.3 as its pipeline, DFlash on, 2026-10-18: decode at 1K 24.1-24.4 t/s against 18.9-19.0, at 8K 20.9 against
   17.8, at 32K 18.6 against 18.5; prefill the same; the long fixture 1.06627 against 1.06890 on the pair/down
   kernels, anchor 1.0689); `DS4_METAL_GLM_SHARED_EXPERTS` (`Q2_K`, `Q4_K`, `0` for neither, or any other value for
   both) sets it (prefill chunks keep the pair/down step and its tiles), and `DS4_METAL_PAIR_EXPERTS` (the same
   values) sets which of the matvecs' own callers' K-quant layers take the pair/down kernels from the core's entries
   -- Q4_K by default (V4's Q4_K layers, V4.1's experts: 0.93-0.96x the matvecs' time on the M5 Ultra at one to four
   rows, 2026-10-18), under sixteen rows, on one machine or a pipeline stage, with no residual to add and no
   selected-expert override.

   The prefill is two orchestrations of core kernels: the expert matrix step (`kernel_mul_mm_id_*`: V4, V4.1 and
   GLM-5.3's IQ2_XXS file) and the routed tiles (lists, mid, down, reduce), which GLM-5.3 calls as one function
   (`ds4_gpu_core_moe_mm_tensor`, its own wrapper until it moved into the core unchanged) and Qwen3.8 drives piece by
   piece from its graph, its shared expert and residual folded into the reduce.

The runtime audit (the encoder timelines of every family and mode, above) was run again after the host moves
(2026-10-18, only that run's timelines read): 314 kernels ran, 72 of them in two or more families,
and none of those outside `ds4/core/`.

## The session batch (2026-10-25)

Batched sessions are a path every family runs, beside one-request decode (CONTRIBUTING.md, "Batched mode is a path of its
own"). The shared scheduler asks the family whether the whole batch is
eligible (`batch.supported`, `batch.session_ok`). If it is, the family encodes
one step (`batch.encode`). `DS4_METAL_SESSION_BATCH_GROUPS=1` lets a family
with an eight-row plain-decode limit process nine to sixteen ready sessions
as two contiguous native groups. Both groups must qualify before either runs;
a refusal leaves the requests available for the existing ordered path. A
failure after submission invalidates all members rather than retrying a token
that may already have advanced. This stages existing kernels: it neither
creates a sixteen-row kernel nor changes how many sessions fit in memory.
For a tensor group, the leader asks every rank about the actual sessions
and proposed row counts before sending work, including when a family can
run the whole batch above its usual width. A rank may have different scratch
space. Each span must agree on per-member execution or the same row collective;
equal session counts alone do not establish agreement. A veto costs no tokens;
a lost connection is an error, not a veto. The ranks must use the same transport version.
Plain group staging does not split mixed prefill or speculative verification.
The separate greedy verification hook (`batch.spec_wide`) lets each family
schedule its existing target and drafter graphs without sharing session
state. V4.1 packs consecutive target rows from independent DSpark windows;
GLM's MTP chain advances across sessions one accepted depth at a time.
Neither operation turns a member count into an equivalent number of
accepted proposals. Only target winners determine which proposals survive.
Each family's encode is its own graph step. The rule for it is the
shared layer's: the batch step runs the same fused regions one-request decode runs, with R rows, from the core's
rows forms (`ds4_gpu_hc_rms_project_rows_tensor`, `ds4_gpu_matmul_q8_0_hc_expand_rows_tensor`,
`ds4_gpu_shared_down_hc_expand_rows_tensor`, `ds4_gpu_attention_output_low_q8_rows_tensor`,
`ds4_gpu_core_qkv_rms_norm_rows_tensor`, `ds4_gpu_shared_gate_up_swiglu_q8_0_rows_tensor`, the routed step's pair
batch below sixteen rows), and a family's hooks touch only what is a session's own: its attention cache and window,
its position, its Engram rows or recurrent state. A rows form a family's rounding points lack (V4.1's BF16 stores)
is added to the core's kernel, not written beside it. A family's batch is timed against turns at two, four and eight
requests; V4.1's ran none of its fused decode and lost to turns (2026-10-25), so one machine took turns until its
batch ran the regions; on them it batches from two sessions, with its DSpark drafter loaded or not (measured on the
Studio alone, 2026-10-30: two requests 59.5 t/s in all against turns' 45.6).
Qwen3.8's delta-net front (the convolution, the alpha and beta row dots, the decay and beta, q and k normalized) is
its own. The one-row body (`qwen4_gdn_front_one`) is the one decode and the session batches run.
Decode runs it as `kernel_qwen4_gdn_front` (`ds4_gpu_qwen4_gdn_front_tensor`): a threadgroup a key head, its rows in
turn, each row convolved, a barrier, the row's q and k norms and its alpha and beta dots, a barrier. A verify window
of two to eight rows, and every fused call of two rows or more (`qwen4_graph_gdn_front`, from `qwen4_graph_linear`
and `qwen4_graph_linear_rows_scan`), runs it as `kernel_qwen4_gdn_front_window`
(`ds4_gpu_qwen4_gdn_front_window_tensor`), one dispatch a layer on the same grid. The only thing a row hands the next
is the convolution history, and a channel's history is one thread's, so each thread takes its channels through the
rows in turn with no barrier, writing the snapshots after the first three rows as the rows in turn do; the alpha
and beta dots read only their own row's input, so every row's run at once, first on the simdgroups the convolution
leaves idle; one barrier; then every row's q and k norms at once, each reading only its own row's convolved values.
The window's pieces (`qwen4_gdn_front_conv`, `_snap`, `_gate`, `_norm`, used by it alone) hold the one-row body's
floating-point expressions as its text writes them, so each value is the same statement on the same operands as in
the rows in turn; the kernel test holds the convolved rows, decay, beta, history and snapshots to the one-row
kernel's over the same rows bit for bit (`check_linear_front_rows_exact`, two to eight rows).
`DS4_QWEN4_GDN_FRONT_WINDOW=0` runs the window's rows in turn; `ds4: Qwen3.8 delta-net front convolves a window's
rows a channel at a time and gates and normalizes every row at once` says the path ran. A tensor-parallel rank's
rows (`qwen4_graph_linear_rows_scan`) are 32 or more, past every fused cap, and the delta split
(`qwen4_graph_linear_split`) has no front, so neither reaches it in practice. Both session batches
(`qwen4_batch_linear` and the ragged one that drafts) run it as `kernel_qwen4_gdn_front_rows`
(`ds4_gpu_qwen4_gdn_front_rows_tensor`): one dispatch a linear layer, its grid's fastest axis the session, each
session's one row, or its token and draft with the first token's history snapshot, through the one-row kernel's own
body (`qwen4_gdn_front_one`) on the history the row table names. `DS4_QWEN4_NO_FUSE` takes every form back to the
matvec, the convolution and the prep, as it does decode.
One-row decode can take the front, the scan and the gated norm as one dispatch, `kernel_qwen4_gdn_one`
(`ds4_gpu_qwen4_gdn_one_tensor`, from `qwen4_graph_linear`), a threadgroup a key head. It runs the one-row front's
body (`qwen4_gdn_front_one`) as `kernel_qwen4_gdn_front` does, ending in its device barrier; then the scan of the
key head's three value heads (`h`, `h + 16`, `h + 32`, the heads whose v channels, decay and beta the front just
wrote), each simdgroup taking four state rows of a value head at a time with `kernel_qwen4_gdn_scan_r4`'s lanes and
statements; then, asked, a device barrier and each value head's gated norm on one simdgroup with
`kernel_qwen4_gdn_out`'s lanes, sum and multiply chain. No value crosses a threadgroup. All three run as one by
default; `DS4_QWEN4_GDN_ONE=1` runs the front and the scan as one dispatch and the gated norm as its own, `=0` the
three dispatches. It declines on a verify window's rows, with history or state snapshots asked, on a tensor rank,
under `DS4_QWEN4_NO_GDN_R4`, and at a scan width other than the default (`DS4_QWEN4_GDN_NSG`); the front, the
scan and the gated norm then run as three dispatches. Under `DS4_QWEN4_NO_FUSE` it is not tried either, and the
layer runs the alpha and beta matvecs, the convolution and the prep, then the scan and the gated norm. Its width
is the front's (`DS4_QWEN4_GDN_FRONT_THREADS`, 1024 on an M5)
capped by what the pipeline holds; no output depends on it. `ds4: Qwen3.8 one-row delta-net layers run ...` says
the path ran. The kernel test holds both stages to the three dispatches word for word (`check_gdn_one`).
Qwen3.8's output projection with its hyper-connection add (`kernel_qwen4_mv_q8_0_hc_combine`) takes two to eight rows
as `kernel_qwen4_mv_q8_0_hc_combine_tok<T>`: the core's multi-token Q8_0 matvec body (`kernel_mul_mv_q8_0_f32_tok_impl`)
reads the weight once for every row, and each row then takes the one-row kernel's own add (`qwen4_mv_combine_add`).
Only the two session batches reach it at more than one row (`qwen4_batch_out_proj`); `qwen4_graph_out_proj` takes the
combined kernel only when `out_combine` is set, which is at one row, so no verify window and no drafter reaches the
rows form. `DS4_QWEN4_COMBINE_ROWS=0` runs the one-row matvec a row again.
Qwen3.8's hyper-connection gate mix (`ds4_gpu_qwen4_hc_gate_mix_tensor`) takes five to eight rows as
`kernel_qwen4_hc_gate_mix_rows<T>_f16_pf`, the same template its three-row form instantiates: each up-weight row is read
once for every row's activations, each row's sum the one-row kernel's lanes and order. It runs where the three- and
four-row forms do (an M5, or `DS4_QWEN4_HC_QUAD=1`), for every `qwen4_graph_hc_mix` of five to eight rows (the session
batches, a verify window, the batch drafter `qwen4_batch_mtp_drafts`, and the layer steps and the MTP steps that take
that many rows) and for the plain session batch's fused FFN mixer (`qwen4_batch_ffn_mix`), which calls the gate mix
itself. `DS4_QWEN4_HC_MIX_ROWS=0` takes `qwen4_graph_hc_mix` back to pairs where its rows are within
`verify_rows_exact` and to the one-row kernel a row on the grid's second axis past it, and takes the fused FFN mixer
back to the one-row kernel a row on the grid's second axis.
The three- to eight-row forms (`_tri`, `_quad`, `_rows<T>`) run eight simdgroups a threadgroup on the M5 Ultra and
four elsewhere (`DS4_METAL_QWEN4_GATE_MIX_NSG=4|8|16` asks for a count; read once), and four where the pipeline
cannot hold the threads (said once on stderr). On the M5 Ultra (2026-11-13) a call took 28.6 us with eight against
31.7 with four at eight rows and 37.2 against 41.1 at four, sixteen no better than eight; on the M5 Max eight was
no faster (37.0 against 36.0 at eight rows, 32.7 against 32.4 at four). Every thread writes the shared prologue's
values from `lo` alone before the barrier, and an output `d = tgpig.x * (ntg.x / 32) + sgitg` is summed by its one
simdgroup over the same lanes and order whatever the count, so the bits are four's; `make test-qwen4-kernels`
compares eight and sixteen with four at two to eight rows through `ds4_gpu_qwen4_hc_gate_mix_nsg_tensor`, the same
call with the count asked.
The core's one-row routed-expert kernels with the shared expert as an extra slot (`ds4_gpu_core_moe_mv_mid_tensor`,
`ds4_gpu_core_moe_mv_down_tensor`: `kernel_core_moe_mv_mid`, `kernel_core_moe_mv_mid_q4k<NR>`,
`kernel_core_moe_mv_down`; called by Qwen3.8's routed step at up to eight rows, `qwen4_graph_moe`, and by Muse
Spark's without a shared expert, which the change does not reach) give the shared slot of two to eight rows to the
first row's threadgroups (`shared_rows` in the kernels' arguments): each takes every row's `core_row_dot` on the
shared weight rows it holds, so the shared expert is read once a call, each row's dot the one-row kernel's. The
MXFP4 down kernel with prefetch already did this for the down projection. `DS4_QWEN4_MOE_SHARED_ROWS=0` gives each
row its own shared threadgroups again.
Two of the kernels behind those functions take two to eight rows on a placement of their own (`row_groups` in the kernels' arguments,
`core_moe_mv_place`): `kernel_core_moe_mv_mid_q4k<NR>` (Q4_K gate/up) and `kernel_core_moe_mv_down_mxfp4_pf` (MXFP4
down with prefetch, an M5's default). The grid is (rows, row groups x slots, 1): the shared slot's row groups first,
then each row group's routed slots, the rows fastest, so a weight row's threadgroups for every row that selected its
expert are launched side by side rather than a whole row's step apart, and gate/up runs at the one-row call's
geometry (on an M5 `_q4k_nr1` at four simdgroups, where two to eight rows took `<2>` at two). A threadgroup runs
the one-row kernel's body on the one-row call's lanes; only which (row group, slot, row) its position names
changes, so each row is the one-row call's bits by construction (`check_routed_rows` in
`tests/test_qwen4_kernels.c` compares them anyway). Callers: Qwen3.8's `qwen4_graph_moe` wherever it runs two to
eight rows on these functions (the session batches, a verify window's down, the layer and MTP steps of that many
rows; the gate/up of two and three rows on an M5 goes to `ds4_gpu_core_moe_mv_mid_direct_rows_tensor`, below).
Muse Spark calls the same functions with IQ2_XXS experts, which take `kernel_core_moe_mv_mid/down` or the IQ2_XXS
kernels, so the placement does not reach it; V4.1, GLM-5.3 Flash and V4 do not call them. One row is unchanged.
`DS4_METAL_DISABLE_QWEN4_ROUTED_ROWS=1`, read once a process (`ds4_gpu_core_moe_routed_rows_disabled`), takes two to
eight rows back to the grid (row groups, slots, rows) and gate/up to the geometry of its row count; the process says
so once on stderr.
The Q4_K gate/up of two and three rows walks each picked expert once for every row that picked it
(`ds4_gpu_core_moe_mv_mid_direct_rows_tensor`, `kernel_core_moe_mv_mid_q4k_direct_rows` and `_nr2`): the grid is
(row groups, slots plus the shared one, rows) at four simdgroups, one or two weight rows a simdgroup
(`DS4_QWEN4_MOE_DIRECT_ROWS_NR=2`). A (row, slot) threadgroup finds every pair of the call that picked its expert
with one ballot a 32-pair word of the selection (up to 128 pairs), returns unless it holds the first, and runs
`core_moe_mv_mid_q4k_pairs` (the gate/up walk the two- and three-row direct form already ran) on those pairs four at
a time, so each pair's sums are that walk's on the one-row call's lanes and order; the shared slot is the first row's
threadgroups taking every row's `core_row_dot`, as the rows placement does, and is left out when the call has none (a
tensor rank that does not hold the shared expert). It reaches `qwen4_graph_moe` at two and three rows on an M5 (or
where `DS4_QWEN4_MOE_DIRECT_VERIFY` asks) on one machine, a pipeline stage, a tensor rank and the session batches,
where `ds4_gpu_core_moe_mv_mid_direct_tensor` (one machine) and the rows placement above (a tensor rank) ran;
`DS4_QWEN4_MOE_DIRECT_ROWS=0` (or `DS4_QWEN4_MOE_NO_DIRECT_VERIFY`) takes those back, and `DS4_QWEN4_MOE_DIRECT_ROWS=N`
(4 to 8) runs it up to N rows. Four to eight rows keep the rows placement's `_q4k_nr1` by measurement: the gate/up is
bound by its weight reads (at four to eight rows each figure 11-12% above its walk, below), and reading an expert once pays only where
rows repeat experts. `QWEN4_EXPERT_ROWS_TIME=1` on the Studio alone (2026-11-15, job log `qexp-time-1115-194259`, us
a call a layer, fresh experts, the form before / this at one / two weight rows a simdgroup, the walk of the form
before): 2 rows 66.0 / 62.0 / 75.4 (walk 55.0); 3 rows 93.5 / 83.3 / 100.4 (71.5); 4 rows 93.9 / 106.2 / 126.3
(84.9); 6 rows 134.8 / 154.0 / 179.2 (120.7); 8 rows 174.3 / 199.3 / 232.5 (155.7); with every row picking the same
ten experts 88 against 66 at 4 rows and 162 against 130 at 8. It declines at one or more
than eight rows, more than 128 pairs, a gate/up other than Q4_K or another rows-a-simdgroup count, before encoding,
and the forms before run; `ds4: Qwen3.8 rows: routed gate/up runs each expert once ...` says it ran, `... declined
...` that it did not. `check_direct_rows` holds it to `ds4_gpu_core_moe_mv_mid_tensor` (the one-row call's bits)
word for word at two to eight rows. Muse Spark's IQ2_XXS experts and the other families never reach it. Qwen3.8's
routed step of two to eight rows on one machine is then, after the router's projection and top-k: this gate/up at
two and three rows (`_q4k_nr1` at four to eight), then the down with its slot sum and hyper-connection add (the
one-to-eight-row row of the table above), two dispatches where it was gate/up, down and `kernel_core_moe_reduce`; a
tensor rank runs this gate/up at two and three rows, the prefetch down and the owned-slot reduce.
For the kernel test's timing only, `DS4_GPU_TEST_MOE_WALK` (`ds4_gpu_test_set_flags`) makes the Q4_K gate/up, MXFP4
prefetch down and reduce entries above dispatch a walk on the same grid and arguments in place of their kernel:
`kernel_core_moe_mv_walk_mid_q4k` (`_nr1`, `_words`, `_words_nr2`: the byte loads of `kernel_core_moe_mv_mid_q4k<NR>`
or the word loads of the direct forms), `kernel_core_moe_mv_walk_down_mxfp4` and `kernel_core_moe_walk_reduce` read
the weight bytes the kernel reads (the shared expert once) and fold them into one bit a simdgroup, nothing computed;
the reduce walk reads one partial an output. No engine path sets the flag.
Qwen3.8's n-gram convolution (`kernel_qwen4_ple_conv`, from decode's and prefill's layer steps such as
`qwen4_graph_forward_tokens_select`, `qwen4_graph_layer_halves` and `qwen4_seg_pre`, and from both session batches)
runs a batch's sessions as `kernel_qwen4_ple_conv_rows` (`ds4_gpu_qwen4_ple_conv_rows_tensor`): one dispatch, each
session's one or two rows through the one-row kernel's body (`qwen4_ple_conv_one`) on the history and snapshot its
entry in the batch's row table names (`ds4_gpu_qwen4_ple_rows_stage`, the block after the layers' delta-net entries).
`DS4_QWEN4_PLE_ROWS=0` runs a dispatch a session again.
`DS4_METAL_DISABLE_QWEN4_ROWS_FORMS=1`, read once a process (`ds4_gpu_qwen4_rows_forms_disabled`), takes back
together the forms above that are Qwen3.8's own, each where it reaches. The session batches' delta-net front goes back
to the alpha/beta matvecs, the convolution and the prep, and their n-gram convolution to a dispatch a session. The
output projection's add of two to eight rows goes back to the one-row matvec a row on the grid; only the session
batches reach it. The gate mix of five to eight rows goes back as `DS4_QWEN4_HC_MIX_ROWS=0` takes it, in every caller
named above: the session batches, a verify window, the batch drafter, and the layer and MTP steps of that many rows.
One-row decode is unchanged, and the batch stays a native batch. It does not reach the core's shared expert rows,
which keep their own `DS4_QWEN4_MOE_SHARED_ROWS=0`. The process says so once on stderr.

V4's session rows (2026-10-31, `metal_graph_session_rows_step` in `models/dsv4/ds4_dsv4.c`) cut each layer at
the phases DSpark's verify rows use (`metal_graph_encode_decode_layer_phase`, `docs/METAL_DSPARK_CORRECTNESS.md`).
What touches a session's own state (the HC mixes and norms, the KV store, the compressor and indexer, the attention,
the router and the routed experts, the head's norm) runs on that session's graph at its own position, recorded as
tapes and replayed side by side; the compressor's pool, which counts on the host, runs a row at a time. The stages
that read the large weights take every row at once through the decode rows forms:
`ds4_gpu_matmul_q8_0_decode_rows_exact_tensor` (q_a and kv, q_b, the output head),
`ds4_gpu_attention_output_low_q8_decode_rows_tensor`, `ds4_gpu_matmul_q8_0_hc_expand_decode_rows_tensor`,
`ds4_gpu_shared_gate_up_swiglu_q8_0_decode_rows_tensor` and `ds4_gpu_shared_down_hc_expand_decode_rows_tensor`.
A decode rows form is the one-row kernel's own code -- the same function and template arguments, simdgroup
count and lane map -- dispatched over a grid whose fastest axis is the row (`kernel_mul_mv_q8_0_f32_grid_rows`,
`kernel_core_attn_out_low_q8_0_f32_rows`, `kernel_core_q8_hc_expand4_q8_0[_vec_hc]_rows`,
`kernel_core_shared_gate_up_swiglu_q8_0_rows`, `kernel_core_shared_down_hc_expand4_q8_0_rows`: the row from
`tgpig.x`, the rest handed to the one-row body), so a row has its one-row bits at any count by construction, one
compile serves every count, and the threadgroups reading one weight block for every row run side by side. A q_a/kv
pair the one-row step fuses with its compressor walks with the fused kernel's four simdgroups
(`DS4_V4_FUSED_QKV_NSG`). The per-count `tok` forms the verify rows take stay the verify's: they sum several rows in
one threadgroup, and V4.1's E4M3 one parted from its one-row kernel by a BF16 ulp at eight rows. The Q8_0 matvec's
entry is the exception with a reason: at two to eight rows it takes the multi-token kernel
(`kernel_mul_mv_q8_0_f32_tok<R>` at the one-row call's simdgroup count, unrounded) or the register rows kernel
(`kernel_mul_mv_q8_0_f32_rows`), each one read of a weight block for every row's sums with the one-row kernel's
walk, lane map and reduction, held to it bit for bit by `test-core-q8-rows` at every installed shape and one to
eight rows, where `ds4_gpu_q8_exact_rows_picks` names it for that GPU (at least 10% ahead of the earlier choice in
every run of the test there; the verify window above), and elsewhere the earlier choice (the rows kernel on a row of
`ds4_gpu_q8_rows_wins`, the grid otherwise); `DS4_METAL_DISABLE_Q8_EXACT_ROWS_TABLE=1` takes every call back to
that. A step takes up
to eight rows (`DS4_VROW_MAX`), more as steps of eight. The rows run by default since an arm on the Studio measured
them faster than turns; `DS4_METAL_V4_BATCH_ROWS=0` takes turns as before. One machine still takes
turns with a support model loaded, a session on placement, SSD streaming, quality or steering, a weight the forms do
not cover (the attention, shared expert and head in Q8_0), or a diagnostic switch the one-row step does not share
with the rows (`DS4_METAL_Q8_MV_NSG`, `DS4_VERIFY_ROWS_SAME_EXPERTS`, the Q4 selected-expert opt-ins). A tensor
world keeps its rule, also when its leader decodes alone (`tp_bound_world`).
`make test-deepseek4-batch-rows` holds every decode rows form to its one-row kernel at V4 Flash's and V4 Pro's
shapes, 1, 2, 3, 4 and 8 rows, NaN-poisoned, word for word.

Where one-request decode runs a fused kernel the batch has no rows form of, the rows form runs the one-row kernel's
body unchanged with the row as the grid's fastest axis (2026-11-01: `kernel_mul_mv_q8_0_f32_multi3_rows`,
`kernel_core_router_bf16w_shared_mid_sigmoid_select_rows`). Each row is then the one-row kernel's bits by
construction, one compiled kernel serves every row count, and the rows that read the same weights are neighbours in
the grid; Metal does not document the order threadgroups run in, so whether neighbours share the weights' read is
what each rows form's kernel test times against the old kernels on both chips. Where that test times the rows form
slower and holds the old kernel to the one-row kernel word for word at the counts it serves, the batch keeps the old
kernel at those counts (GLM-5.3 Flash's KDA q, k and v and DSA q_a and kv_a at 2 to 8 rows,
`ds4_gpu_matmul_q8_0_rows_read_weights_once`). A one-row kernel whose last threadgroup
finishes the work (the router's selection after every logit is stored) keeps a completion counter per row. A batch
kernel that only computes the same thing is not enough: GLM-5.3 Flash's batch projected its router with the prefill's
tensor matmul, which sums each logit in another order than decode's fused router, so a batched session could route
to other experts than it would alone.

A batch's rows recorded and replayed side by side (`ds4_rows_taped`, `core/ds4_core_rows.c`): each row's
dispatches are encoded into a tape of their own (`ds4_gpu_tape_begin_row` and `ds4_gpu_tape_end`), and when every
row recorded, the tapes replay together (`ds4_gpu_tapes_replay`); the tapes are freed either way. It says which of
four things happened -- replayed, a row not recorded (a blit, or no tape could start), a row's encode failed, the
replay failed -- and the family decides what each means: V4's session rows step encodes the rows one at a time when
a row was not recorded and fails the step otherwise; V4.1's session batch encodes them one at a time on anything
but a replay. V4's DSpark verify rows keep their own loops: they replay twice under `DS4_VERIFY_ROWS_DOUBLE`, add a
shared tape (`ds4_gpu_tapes_replay_extra`), record segments of a row range and turn tapes off with
`DS4_VERIFY_ROWS_DISABLE_TAPES`.

A batch of sessions' own state in one dispatch (2026-11-13): a rows kernel reaches each row's own buffer (a
session's window, cache or pool state, a buffer the batch does not own) through a table of GPU addresses, one a
row. The host side is `ds4_core_bind_rows` (`core/ds4_core_dispatch.m`): each row's tensor, its offset and the
bytes the kernel touches, checked against the tensor, written as `ulong`s into the argument table at one index
(`setBytes`, up to `DS4_GPU_BIND_ROWS_MAX` rows), every buffer declared with `useResource` and its usage, which
also tells Metal to track the buffer's hazards (the engine's tensors are tracked, so the rows kernel is ordered
against the dispatches before and after it as a bound buffer would be). The Metal side is `core_row_floats`
(`core/core_rows_addr.metal`, loaded before the family files): row r's `device float *` from the table. The
kernel runs the one-row kernel's body, factored into a `noinline` function both call, with the row from the grid
and an argument block a row. A direct binding a row would not fit: a kernel has 31 entries in its buffer argument
table. Callers: V4.1's session batch, each stage off unless `DS4_METAL_V41_ROWS_<STEP>=1` names it: its front
(`kernel_dsv41_rope_qkv_fp8_store_sessions`, each row its own
session's KV window) and its heads (`ds4_gpu_attention_decode_heads_gather_sessions_tensor`,
`core/ds4_core_attention.m`): one stage dispatch (`kernel_core_flash_kv_stage_gather_f16_sessions`, the one-row
gather stage's body `core_flash_kv_stage_gather_row` with each row's window, compressed cache and picked ids from
three address tables), one flash dispatch a key count, and one reduce over every row
(`kernel_dsv41_flash_reduce_round_unrope_sessions`, V4.1's back as its epilogue; the core reduce body
`ds4_flash_attn_vec_reduce_at` takes the row's destination). The flash kernel's choices follow a row's key count
(its simdgroups, its pad path) and its argument block names one key count, so rows are grouped by key count, each
group its own region of the staged keys, the pad and the partial sums; a group whose rows are not where the batch
holds them reads its queries from a copy the stage dispatch makes. A row with no compressed rows yet (layers 0-1,
a session's first token) takes the raw-window path a row at a time, as before. The publish (`ds41_publish_rows`) keeps
each session's pool state and caches through the same tables: `kernel_dsv41_pool2_sessions` pools a row at an odd
position with its own kept pair or keeps an even row's pair (one dispatch), the norm, the index key's F16
projection, its norm and both ropes run over the batch rows into a scratch, and
`kernel_core_quantize_pack_fp4_sessions` packs each publishing row's index key and latent into its own caches at its
own row (the one-row pack bodies `core_quantize_pack_fp4_e8m0_row` and `_e4m3_row`), copying the rows back to each
session's views. A table holds up to `DS4_GPU_BIND_ROWS_MAX` (16) entries: eight rows' index key and latent
in one pack. The argument blocks travel by
`setBytes` (eight rows of rope arguments are 1,216 bytes, under its 4 KB). GLM-5.3's session batch reaches each
session's own state the same way, each stage off unless `DS4_METAL_GLM_ROWS_<STAGE>=1` names it (KDA, STORE, POOL,
CORE): its KDA recurrence (`kernel_glm53_kda_decode_sessions`, conv and recurrent state)
and its DSA q/kv norms and compact store (`kernel_glm_qkv_norm_store_compact_kv_sessions`, latent and rope caches,
each row its own position and capacity in its argument block; the rope cache is one byte while `n_rot` is 0 and is
bound at zero bytes), its pooled-key update (`kernel_glm53_indexer_pool_update_sessions`, pool cache and both tails)
and the selected list of rows below 2,051 positions (`kernel_glm_fill_selected_range_sessions`), and its attention core
(`ds4_gpu_glm_attention_indexed_decode_lora_sessions`): one dispatch a kernel variant its rows take, each row's
latent and rope caches, selected list and partial sums from tables and its queries and output from tables over the
batch's rows.

Muse Spark's session rows (2026-11-13, `muse_rows_step` in `models/muse/ds4_muse.c`, on by default since an arm on
the Studio measured them faster than turns; `DS4_METAL_MUSE_BATCH_ROWS=0` takes turns) follow V4's: one owner session's scratch holds up to eight rows a
step, more as steps of eight. Once over every row: the embedding and its plain norm, the weighted norms (attention,
q and k a head at a time, pre-expert, output), the dense projections through the decode rows forms, the head norm
with its gate, the residuals with the next norm, the narrowed router, the router's top eight, the experts' gate/up
and down at R tokens, the per-slot-norm combine and the softcap over the R rows of logits. The narrowed router goes
through `ds4_gpu_matmul_narrow_rows_exact_tensor`, a session batch's entry that takes only forms that are the
one-row kernel over the rows -- `kernel_mul_mv_bf16w_f32_4_rows` for a BF16 copy, the E4M3 dispatcher's grid form
(`kernel_mul_mv_e4m3b_f32_4` over a grid of rows) for an E4M3 one -- never the `tok` or held forms, which sum
several rows in one threadgroup; it refuses without a narrowed copy. A router with no narrowed copy (Muse's file
holds it in real F32) then takes `ds4_gpu_matmul_f32_rows_exact_tensor` (`kernel_mul_mv_f32_f32_4_tok<n>`) for two to
eight rows, in the session batch and in a verify block (`muse_router_rows_exact`): each row keeps the one-row
kernel's lanes, block order and reduction, so it is the one-row F32 value (`make test-muse-batch-rows`, every row
count from 2 to 8 at 8192 -> 256); one row, or a narrowed copy the rows entry refused, runs the one-row narrowed or
F32 call a row. V4.1's batch keeps `ds4_gpu_matmul_narrow_rows_tensor`. The dense rows forms are
`ds4_gpu_matmul_q8_0_decode_rows_exact_tensor` and `ds4_gpu_matmul_q6_K_decode_rows_exact_tensor`
(two to four Q6_K rows read each block once through `kernel_mul_mv_q6_K_dense_tok<T>_f32`, every row the one-row
kernel's value (`--q6-tok-rows`, `make test-muse-batch-rows`); five to eight run
`kernel_mul_mv_q6_K_dense_f32_grid_rows`, `core/core_moe_vec.metal`: `kernel_mul_mv_q6_K_f32_impl<2>`, the
one-row dense kernel's own call, the row from `tgpig.x`); its callers are Muse Spark's session rows and verify rows
and HY4-Flash's session rows,
and the one-row `kernel_mul_mv_q6_K_dense_f32` is unchanged. The one-row step joins q, k, v and gate in
`kernel_core_mv_join4`, whose simdgroup count is the Q8_0 call's; whether it joins is
`ds4_gpu_matmul_join_decode_takes` (the join's own refusals, moved into a function the join calls), and when it
does the batch's Q6_K q takes the join's count (`joined`), otherwise the one-row quant matvec's
(`DS4_METAL_Q4_MV_NSG`); a Q8_0 row's count is the same in the join, the three-matrix dispatch and its own under
65,536 outputs. On tapes (`ds4_rows_taped`, the core's record-and-replay loop V4's and V4.1's batches call), at
each session's own position over its own cache: the rotary tail (sliding layers), the K/V store, the window mask
and the attention, replayed side by side; a row the tapes did not record runs every row a session at a time, and a
row or a replay that failed fails the step, as V4's does. A row at a time, each on its row's view, because the
R-row call would pick another kernel: the Q4_K experts' gate/up (it picks its rows a simdgroup by the token count
on an M3 Ultra and an M5; no file the engine offers or the house recipe makes has Q4_K gate/up experts), and the
steering projections (each session's own scale). Turns, with the reason under `DS4_METAL_SESSION_BATCH_LOG`: without the variable, a tensor world, a
pipeline stage or layer slice, SSD streaming, a graph debug dump, a dense weight neither Q8_0 nor Q6_K on whole
256-blocks (or Q6_K under `DS4_METAL_DISABLE_Q4_MV_CLASSIC`), or no session whose scratch holds every row. A
conversation with an image batches like any other: its image rows are placed while its prompt is read, and a
decode step places none. The batch log line says `native_muse_rows=1`. `DS4_METAL_MUSE_ROWS_FLUSH=N` commits the
step's command buffer without waiting after every N layers (`ds4_gpu_commit_point`, as V4.1's batch does), so the
GPU runs the first layers while the rest are encoded; unset or 0 keeps one commit at the end. Opt-in until an arm
measures it faster; the engine says `ds4: Muse Spark's session batch commits every N layers` once, and ignores it
with `DS4_METAL_UNRETAINED_COMMAND_BUFFERS` (a committed part would not hold the scratch the rest replaces).
`make test-muse-batch-rows` holds each of these calls and the tapes to the one-row calls at Muse Spark's shapes,
1, 2, 3, 4 and 8 rows, NaN-poisoned, word for word; `make test-metal-session-batch` on the model holds the whole
step to one-row decode (`tests/README.md`).

The exact dense rows dispatch (2026-11-21, `ds4_gpu_matmul_rows_exact_tensor` in `core/ds4_core_matvec.m`): one
entry for a dense weight over R rows, each row the one-row call's value. Q8_0 goes to
`ds4_gpu_matmul_q8_0_decode_rows_exact_tensor`, Q6_K to `ds4_gpu_matmul_q6_K_decode_rows_exact_tensor` (with the
caller's `joined`), BF16 to `ds4_gpu_core_matmul_bf16_decode_rows_tensor`, F32 to
`ds4_gpu_matmul_f32_rows_exact_tensor` in steps of at most eight rows, a step it refuses (under
`DS4_METAL_DISABLE_F32_MV_TOK`, or a width it does not take) a row at a time on the one-row F32 call.
`ds4_gpu_matmul_rows_exact_takes` says beforehand whether a weight is admitted: Q8_0, BF16 and F32 always, Q6_K on
whole 256-blocks with `DS4_METAL_DISABLE_Q4_MV_CLASSIC` unset (the same test the Q6_K rows kernel and the join
use). Callers: Muse Spark's session rows and verify rows (dense projections and the F32 router), GLM-5.3's decode
rows (Q8_0 and BF16), HY4-Flash's session rows. The session rows' bookkeeping is in `core/ds4_core_rows.c`:
`metal_graph_tensor_row_view` (one row of a float tensor), `ds4_rows_views_make`/`_free` (a family's per-row views,
all or none), `ds4_rows_logits_copy` (each row of the batch logits to its session),
`ds4_session_batch_read_logits`, `ds4_session_batch_say_once` and `DS4_SESSION_BATCH_ROWS` (sixteen); Muse Spark's
and HY4-Flash's batches call them.

HY4-Flash's session rows (2026-11-21, `hy4_rows_step` in `models/hy4/ds4_hy4.c`): one owner graph's scratch, the
engine's shared workspace, holds up to its prefill cap of rows a step; more run as steps with a commit between.
Over every row at once: the embedding and the four-stream spread, the hyper-connection reads, every dense
projection through `ds4_gpu_matmul_rows_exact_tensor` (one row on the one-row call; a weight it does not admit a
row at a time), the router's batch select (`ds4_gpu_router_sigmoid_select_batch_tensor`, the one-row select's
pipeline with the row from the threadgroup), the int64 expert pairs and the head in steps of eight rows. A session
at a time on its own row's views: the rope, the latent and rope caches, the indexer and pool, and the attention.
`make test-hy4-batch` holds the step to each session decoded alone at every row count from 1 to 9, at 129 rows in
two steps, and on two mirrored ranks (`tests/README.md`).

Active-expert tiled MoE and tiled small-batch dense matvecs (2026-11-25, `core/core_moe_mv.metal`,
`core/core_matvec.metal`, `core/ds4_core_moe.m`, `core/ds4_core_moe_pair.m`, `core/ds4_core_matvec.m`):
- `ds4_gpu_core_moe_tiled_tensor` groups active `(token, slot)` pairs by expert into tiles of up to 4
  (`kernel_core_moe_active_tiles`) and launches `mid` and `down` indirectly (`dispatchThreadgroupsWithIndirectBuffer:`)
  so each active expert's weights are read once per tile across `B = 2..16`:
  - `IQ2_XXS + Q2_K` (DeepSeek V4.1): `kernel_core_moe_mv_mid_iq2xxs_weighted_tiled[_nr2]` +
    `kernel_core_moe_mv_down_q2k_exact_tiled` + pre-weighted `kernel_core_moe_reduce` (bit-exact with
    `ds4_gpu_routed_moe_one_tensor`, 0.0 diff).
  - `IQ2_XXS + IQ2_XXS` (Muse Spark): `kernel_core_moe_mv_mid_iq2xxs_tiled[_nr2]` +
    `kernel_core_moe_mv_down_iq2xxs_tiled[_nr2]` (bit-exact with `ds4_gpu_core_moe_mv_*_tensor`).
  - `Q4_K + MXFP4` (Qwen3.8): `kernel_core_moe_mv_mid_q4k_tiled[_nr1]` + `kernel_core_moe_mv_down_mxfp4_tiled`.
  - GLM-5.3 and HY4-Flash `Q4_K + Q4_K` keep their existing grouped bit-exact `pair_batch` paths (and GLM-5.3 Q2 keeps
    `ds4_gpu_routed_moe_rows_tensor`). Opt-out: `DS4_METAL_MOE_TILED=0`.
- `ds4_gpu_matmul_q8_0_batch_rows_tensor` (`kernel_mul_mv_q8_0_f32_rows[_rbf16]` tiled across `tgpig.y` in 8-row
  strips for `B = 4..16`, bit-exact `0.0`) and `ds4_gpu_matmul_q6_K_batch_rows_tensor`
  (`kernel_mul_mv_q6_K_dense_tok4_tiles_f32` wrapping `kernel_mul_mv_q6_K_f32_tok_impl<2, 4>` plus remainder dispatch
  for `B = 5..16`, bit-exact `0.0`). Callers: `ds4_gpu_matmul_rows_exact_tensor` (Muse Spark, GLM-5.3, HY4-Flash),
  DeepSeek V4.1 (`ds41_matmul_batch`), and Qwen3.8 (`qwen4_gemv_rows`). Opt-out: `DS4_METAL_BATCH_DENSE_FAST=0`.

## Operation 2, 16-bit activations and merged chains: the plan (2026-10-18)

The operator's direction, 2026-10-18: bfloat activations end to end plus merged
elementwise chains, every family; the small items stop until it lands.

Where the gap was (measured on the Studio alone, 2026-10-18: an 8K prompt, warm, one token
out; xctrace's Metal System Trace attached to each serving process, the GPU
time of every command buffer):

| 8K prefill | ours | oMLX 0.7.1.dev2 |
|---|---|---|
| GLM-5.3 Flash (ours Q4_K-AttnQ8, oMLX oQ4e) | request 4.34 s; GPU busy 4.16 s of 4.22 (98.7%), 193 buffers | first token 3.58 s; GPU busy 3.21 s of 3.64 (88.2%), 2,324 buffers |
| Qwen3.8 | request 2.21 s, prefill 2.08; the GPU 1.75 s, layers 2-47 in one buffer | first token 1.56 s; GPU busy 1.36 s of 1.57 (86.4%), 1,278 buffers |

The gap was GPU work, 1.30x oMLX's on GLM-5.3 Flash and 1.29x on Qwen3.8,
and on Qwen3.8 a third of a second more with the GPU idle inside the
prefill. xctrace's command line offers no shader timeline (per-kernel
rows), so per kernel came from the engine's encoder timelines (the same
prompt, 2026-10-18; kernels summed, which the timeline inflates for small
dispatches: read the shares):

| Kernels by class, 8K | GLM-5.3 Flash Q4 | Qwen3.8 |
|---|---|---|
| float to half conversions (`core_f32_to_f16`) | 0.092 s | 0.056 s |
| the streams: hyper-connection kernels, norms, adds | 0.305 | 0.196 |
| other elementwise: MoE reduce, router select, SwiGLU | 0.176 | 0.091 |
| row padding for the core (`core_rows_pad`) | 0.118 | 0.065 |
| all kernels | 5.268 | 2.397 |

That was 13% of GLM-5.3 Flash's summed kernel time and 17% of Qwen3.8's --
less of the GPU's real time, since the sum (5.27 s) ran past the 4.16 s the
trace measured with no timeline, and the conversions and pads are thousands
of small dispatches the timeline inflates most -- and memory-bound.
V4's timeline is distorted (the timeline mode slows its packed expert kernel
about three times), so its share is not read from it. The matmuls themselves
were at MLX's rate (above). Halving those bytes and the passes over them was
what this plan could win -- an estimate, not a measurement: about half of
that class, with Qwen3.8's idle third of a second on top. GLM-5.3 Flash's remaining
gap was in its attention, KDA and dense projections, which this plan does not
touch.

The formats:
- The streams are bfloat: Qwen3.8's, GLM-5.3 Flash's and V4's
  hyper-connection streams, the full GLM-5.3's residual, V4.1's. A stream
  grows over the layers; bfloat keeps float's 8-bit exponent ("a truncated
  version of float", MSL 2.1), half stops at 65,504.
- A projection's input rows stay half, the core's operand since the 2026-10-17 change:
  they are normalized, and half's 10 stored mantissa bits are finer than
  bfloat's 7. Their producer (a norm, a mix, SwiGLU, the gated delta's
  output) writes the half itself; the float copy and its conversion go.
- A projection writes 16 bits: bfloat into a stream, the residual add folded
  into the matmul's epilogue; half where another projection reads it.
- Float stays where values accumulate or are chosen: the KDA and gated-delta
  states, attention's softmax and sums, a norm's sum of squares, the
  router's logits and top-k, the logits.
- Prefill rows only, a call of more than 32 rows (the core's own line).
  Decode and verify rows keep float: a verify must give the one-row decode's
  bits (SPECULATIVE_DECODING.md), and their activations are kilobytes.
- The splits carry the 16-bit rows: a tensor world's prefill gates and a
  pipeline's prefill hand-off move half the bytes.
- Float to bfloat rounds to nearest even or toward zero, whichever the device
  does (MSL 8.2 allows either); the kernel tests measure which on the M5
  before a kernel relies on it.

The merged chains, from the timelines' kernel order between two
projections:
- Qwen3.8: each projection is `core_f32_to_f16`, the tile kernel,
  `core_rows_pad`, again for the tail rows; between the mixer and the MoE,
  `hc_combine`, `hc_norm_reuse_f16`, the HC down projection, `hc_lo_act`, the
  up projection, `hc_mix_rows_hx`; after the experts `moe_reduce` folds the
  combine. Merged: reduce or combine with the next norm in one pass over the
  stream, the activation and the mix in one, no conversions or pads.
- GLM-5.3 Flash: `moe_reduce`, `add2`, `dsv4_hc_expand4`,
  `hc_project_rows_part_bf16`, `dsv4_hc_split_weighted_sum`,
  `rms_norm_mul_f32_4_h`. Merged the same way.
- V4: `dsv4_hc_expand4` (shared with GLM-5.3 Flash), the weighted sum with
  its norm (already one kernel), `dsv4_moe_sum6_f32`, the head norm with the
  rotary tail.
- The full GLM-5.3: the add and the norm.
- V4.1: its own `dsv41` chain; on 2026-10-18 its file ran on no machine here, so
  its share was code and kernel tests only.

The phases, each a landing of its own; a path that changes the arithmetic
ships opt-in and its default flips in a landing that carries the scores:
0. GPU idle. Qwen3.8's prefill chunk goes to the GPU every four layers
   after the second, not as one buffer for layers 2-47 (2026-10-18).
   The same bit for bit (the 8K texts and all 2,928 per-layer
   hashes equal), and no faster: on the Studio alone (2026-10-18, 8K, A B A B)
   1.915 / 1.883 s against one buffer's 1.925 / 1.885 and 1.921 / 1.885. So
   the trace's 111 ms idle was not the host encoding layers 2-47. GLM-5.3 Flash was
   busy 98.7% already.
1. The stream operations in bfloat in the shared layer, with their tests: each
   output equals the float kernel's value rounded once to bfloat, at the
   real shapes, every row-count class, poisoned buffers.
2. The streams bfloat, every family in the one phase.
3. The projections' 16-bit epilogues; the conversions and pads go.
4. The merged chains.

What phases 1 and 2 found (2026-10-18):
- For the stream GLM-5.3 Flash and V4 share (opt-in DS4_STREAM_BF16=1): the expand, the
  weighted sums, HC pre's projection, the drafter's capture and the
  embedding's repeat take a bfloat stream from a flag the GPU tensor carries;
  GLM-5.3 Flash's single-machine prefill sets it. `make test-stream-bf16`
  checks each against its float form. A bench of the expand on the M5 Max:
  1.093 -> 0.605 ms at 4,096 rows, both at ~553 GB/s; float to bfloat
  rounded to nearest even there (every one of 67,108,864 stores).
- The same for Qwen3.8's stream R (the same
  switch): the HC norm and its reuse form, the combine, the MoE reduce, the
  PLE gate and conv, the GPU embedding; R is widened into hc_u at the
  trunk's end, so the head and the MTP stages read float.
  A template for it moved float Qwen3.8's bits at the PLE conv (fast math
  compiled `R + (g + s)` differently from the `R += g + s` it replaced: 30% of
  the residual's values, layer 1 on, alone and pair); the float form is back
  (the PLE gate and conv run from the old source
  and the new on the same fixed inputs, outputs compared byte for byte).
  The first two runs of it never got the engine's line, so their numbers
  were float's; the prefill now says why when the switch is asked for and
  refused. Their reason was the prompt-row dump flag, which the session sets
  on every prefill though the dumps read the stream only when one is
  configured; a configured dump or hash is what refuses now.
- Measured on the Studio alone: GLM-5.3 Flash Q4 (the speculative prefill off) 8K 4.205 / 4.193 -> 4.156 / 4.165 s, 32K 18.354 -> 18.233 s, the long fixture 0.66218 -> 0.65561 (anchor 0.66239), the stream's kernels being a small share of the GPU's time; with the engine's line present, Qwen3.8 (qwen38-q4k) 8K 1.926 / 1.930 -> 1.886 / 1.888 s, 32K 8.133 -> 7.942 s (-2.1%, -2.3%), the long fixture 0.12464 -> 0.12618 (anchor 0.12533), and V4 (ds4f-vision-q2-q4) 8K 6.116 / 6.125 -> 6.152 / 6.098 s, 32K 26.097 -> 26.048 s, the long fixture 0.33119 -> 0.33069 (anchor 0.32777): no change past the noise for V4.
- So it is on by default for GLM-5.3 Flash and Qwen3.8
  (DS4_STREAM_BF16=0 keeps float). V4 had the same switch: its prefill ran the kernels
  GLM-5.3 Flash's does plus the expand with an add. It measured no faster, so it came out
  again: V4's stream is float, and the two wrappers it had taught a bfloat stream (HC pre's projection
  fallback, the expand with an add) refuse one. V4.1 runs only as a pipeline;
  the splits keep float streams. A dump or a hash of a bfloat stream reads its
  values widened to float exactly (metal_graph_debug_dump_tensor,
  qwen4_read_stream_f32), so the golden set's hashes describe the default
  path.
- What the same trace work found bigger: oMLX 0.7.1.dev2's own routed-expert
  kernel (omlx/patches/m5_gather_qmm_nax.py: single-expert 128-row tiles,
  128-deep K steps, the gate/up SwiGLU in its epilogue, a tile-on-x grid), on the work that was a third
  of our GLM-5.3 prefill. Its first runs were at different heat (dev2's own down drifted
  19.3 -> 22.2 ms over three back-to-back runs on the M5 Max). Interleaved,
  at 8,192 tokens on the M5 Max: our down 32.0 ms (the down kernel's time =
  the routed block's minus the block's with the down skipped), dev2's 21.6-22.2
  with its own plan and 25.5-26.3 forced into our tile structure (64-row
  tiles, 64-deep steps, two barriers a step, the plain grid). On the M5 Ultra
  dev2 ran 29.84 ms a layer at 8K against our routed block's 38.0.
- Split of our down at 8K (diagnostics, not exact): without its weight
  dequant ~21 ms, without its tensor ops ~19 ms, both 32 ms -- the two phases
  overlapped by ~8 ms; the dequant arithmetic itself was ~0.6 ms (stored raw, the
  block was 0.7% faster), the output stores ~2 ms.
- Landed (the same bits, kernel test
  test_qwen4_moe_mm_specialize's tensor-tile case at 1-8,193 rows): the down
  tiles double-buffered (the next step's nibble words fetched before the
  tensor ops, dequantized after them with 16-byte stores, one barrier a
  step), registers filled by the measured operand layout and the blocks
  written from them, on every device; the gate/up tiles with gate and up
  paired in one block (dev2's epilogue design), double-buffered, on an M5
  Ultra at GLM-5.3 Flash's shape (Qwen3.8's measured -8% / +8.5% / -2% at
  2K / 4K / 8K, so it keeps the landed tiles). Numbers in the commit.
- Qwen3.8's MXFP4 down rows take the double-buffered down tiles too
  (the same bits; the fetch keeps a step's two 17-byte
  blocks, the store is qwen4_dequant_raw16's arithmetic). Numbers in the commit.
- The direct test came last: dev2's own kernel,
  compiled verbatim from the source MLX generated for it and run alone, did
  the down in 20.95 ms at 8K on the M5 Max (ours ~30). With only its loader
  reading our Q4_K rows it did 20.56 ms, so the gap was the kernel code, not
  the format. Its down tiles now run with a Q4_K loader and our float-partial
  store, the same bits: core/core_moe_routed.metal (first models/qwen4/), a library of its
  own. The gate/up followed: dev2's paired tiles
  over our separate gate and up tensors, with the engine's SwiGLU on the
  float accumulators in place of dev2's half-precision one, so the bits stay
  the engine's. Then Qwen3.8's MXFP4 down rows, with a loader of dev2's kind
  (MxQ) over our 17-byte blocks. Amazon Ergo (Q2 `IQ2_XXS`/`Q2_K` and `MXFP4`
  with `bfloat` ReLU² `up` and `down`, `kernel_core_moe_routed_up_relu2_*` /
  `kernel_core_moe_routed_down_bf16_*`, switched via `DS4_CORE_MOE_RELU2_NAX_MODE`)
  and `half` SwiGLU `IQ2_XXS`/`Q2_K` callers (DeepSeek V4.1 Q2 and Muse Spark,
  `kernel_core_moe_routed_mid_{iq2,q2k}_*_all` / `kernel_core_moe_routed_down_{iq2,q2k}_*`,
  switched via `DS4_CORE_MOE_ROUTED_IQ2`) share the same `core_moe_routed.metal`
  tile loaders (`IQ2QT`, `Q2KQT`, `MxQT<DT>`).
- The bench behind those figures read its outputs back between timed
  passes, so the pass after each read ran on an idle GPU: an A/A on the M5
  Ultra read -10.8% at 4K tokens, twice. Re-measured with the read-back
  after the timed passes, ABBA order and medians (A/A within 0.3%), the
  routed block against the engine's tiles: on the M5 Max dev2's tiles won
  at every size (GLM-5.3 Flash's down -6..-16%, gate/up -8..-24%; Qwen3.8's
  gate/up -11..-16%, MXFP4 down -4.4..-12.5%); on the M5 Ultra the 128-row
  tiles won (GLM down -3.2..-3.8%, gate/up -8.8..-11.1%, Qwen3.8 gate/up
  -9.4% at 8K) and the 64-row ones won at Qwen3.8's expert width of 640
  (gate/up -3.3..-4.1%, MXFP4 down -2.6..-7.5%) but lost at GLM-5.3's 2,048
  (+2.6..+11.5% at 28-57 rows an expert). The machines did not disagree:
  the bench did. The "tried and not kept" figures below on the paired and
  register-operand gate/up tiles came from the same bench and were not
  re-measured.
- Tried and not kept (the routed block timed alone on random weights, the
  switch toggled each round, outputs bit for bit unless said): 128-token
  down tiles on eight simdgroups (+11..+20%), 128-deep K steps (no gain),
  weight rows padded in threadgroup memory (+-0.4%), the 16 x 32 x 16 op
  (+5% through tensor loads, +6% from registers), relaxed precision (no
  change: the spec relaxes float inputs only), fewer idle tile slots
  (+-0.2%), the gate/up tiles double-buffered with two accumulators (+16..+33%),
  the paired gate/up tiles on the M5 Max (+2.2%), the register-operand gate/up
  tiles on the M5 Ultra (+6..+7%).

Each phase ends with the golden set recorded anew (the texts move), the long
fixture's score against the previous one and against the anchor (CONTRIBUTING.md's
quality budget: identical for an exact step, at most 1% worse a step on the
family's large official set, 3% in all from the anchor), the long-path gate,
ours against oMLX at
8K and 32K, and the pair and three ranks.

## How it ties to the speed work

The prefill gap is in the matrix multiplies. Port MLX's approach
(https://github.com/ml-explore/mlx, its Metal matmul and quantized-matmul kernels) into
operation 1 of the shared layer, then move each family onto it. The speed work and this
cleanup become the same work.

## Rules for doing it

- Before any kernel or dispatch change, list its callers and its line in each family's
  timeline. If more than one family runs it, a family-named kernel is called from another
  family's code, the families differ only by shape, format or activation, or it is one of
  the operations listed above, the change is made in `ds4/core/`, never in a family's
  folder; a shared operation found in a family's folder is moved here first, bit for bit,
  in a landing of its own, and a family running the operation in a kernel of its own moves
  onto the shared one in a later landing that carries its score (CONTRIBUTING.md: "A shared
  operation lives in the shared GPU layer"; scripts/layer-guard.sh). The routed-expert step
  stayed in `models/qwen4/` after the layout commit and took three landings of oMLX dev2's
  kernel there on 2026-10-18, none of which reached DeepSeek V4 or V4.1.
- One operation at a time in the code, every family moved onto it together (CONTRIBUTING.md:
  "Every model family, not one").
- The finished plan keeps each family's greedy text identical and its long-fixture score within
  spread (ds4/docs/SPECULATIVE_DECODING.md for speculation), measured through the app.
- Speed is measured against oMLX 0.7.1.dev2 on the same Studio, warmed.
- Remove the family-specific path the shared operation replaces, in the same landing.
- Update `ds4/docs/ADDING_A_FAMILY.md` as the layer grows: the goal is that a new family is
  mostly a description in shared operations.
- No barrier across a grid's threadgroups inside a kernel: nothing in Metal guarantees that all
  of a grid's threadgroups run at once. DeepSeek V4's HC-expand fusion into the next HC pre-norm (`kernel_core_hc_expand4_rms_norm_mix_f16_cluster2_pre_norm`, on only at world 2) had a grid-wide spin barrier, and the ranks of a tensor world stopped agreeing; with the expand in its own dispatch (`kernel_core_hc_expand4`), as on one machine, the ranks agreed again (2026-10-11; `DS4_METAL_HC_EXPAND_PRODUCER_FUSE=1` brings the fused kernel back for measuring only). A consumer that needs all of a producer's output starts a new dispatch, or takes
  a last-arriver counter: every threadgroup publishes, and only the one that brings the count to
  N runs the epilogue, so nobody waits (ADDING_A_FAMILY.md, "A last-group reduction publishes
  through atomics").
- Data that crosses threadgroups lives in `coherent(device)` buffers (device memory is only
  threadgroup-coherent by default, MSL §4.8) or is stored and loaded as device atomics, ordered
  with `atomic_thread_fence(mem_flags::mem_device, ...)` at device scope (MSL §6.16.3). When V4's
  kernels moved into the core, the one plain cross-threadgroup read was the expand seam's
  (`kernel_core_hc_expand4_rms_norm_mix_f16_cluster2_pre_norm`, at world 2), whose threadgroups
  read the whole stream the others wrote before its spin barrier; its stream became
  `coherent(device)` then.
- No neural accelerators in one-row decode: BaseRT found they gave decode nothing. An indirect
  command buffer removes CPU encoding, not GPU time, and a tensor gate's wait sits between
  command buffers, so an ICB could only span gate to gate.
- Every fused region takes R rows in 1..8, each reduced in one-row decode's order. A fusion that
  keeps the reduction order and every rounding point lands on the golden set; one that changes
  either is scored, opt-in first (written for V4.1's regions, 2026-10-24).
- A rounding a family applies to a producer's output is the producer's store, not a pass after it.
  The core's producer carries an `_rbf16` instantiation (a template flag; a function constant only
  where the pipeline is already built from constants, as the flash attention kernel's
  `FC_flash_attn_ext_rbf16`), and the family asks for it by putting the producer's call inside
  `ds4_gpu_core_store_bf16_begin`/`_end`. A wrapper that stores its output in more than one
  dispatch (the Q8_0 tensor matmul's body and padded tail) takes the bracket after its last
  dispatch and only when every part rounded; a bracket left untaken means the family's pass runs,
  and since the rounding is idempotent the bits are the pass's either way. A producer that rounds
  an output of its own inside (the attention output's low projection) asks
  `ds4_gpu_core_bf16_store_fold()` instead of a bracket. DeepSeek V4.1's many-row passes -- the
  prefill sweep's and the session batch's norms, HC sums and expands, the add of routed and
  shared, the shared SwiGLU, the Q8_0 tensor matmul, the attention output and the attention
  heads -- are folded that way (`DS41_ROWS_ROUNDED`), and its prefill says once how many of a
  layer's roundings its producers stored. The opt-in tensor-unit indexed attention
  (`DS4_METAL_V4_ATTN_NAX=1`) has no `_rbf16` store and leaves the bracket untaken, so its heads
  keep the pass. `DS4_METAL_DISABLE_BF16_STORE_FOLD=1` keeps every
  many-row rounding a pass; `DS4_METAL_DISABLE_STORE_BF16=1` keeps the one-row step's as well.
  Each folded producer is proved by `make test-core-bf16-store-fold`, which also fails when a fold
  that must engage did not. V4, GLM-5.x, Qwen3.8 and Muse have no rounding pass between the
  kernels of their text graphs and never open the bracket.
- A sweep waits for its GPU only where the CPU needs the GPU's result or must touch memory a
  queued batch still uses. `ds4_gpu_end_commands_overlapped` waits for the batch committed
  before, commits the current one and returns, so one batch at most is in flight while the
  next is encoded, and no ordering between command buffers is left to the GPU; afterwards a
  host `ds4_gpu_tensor_write` or `_read` waits for it by itself. What a sweep writes on the host
  for each chunk goes through the batch instead (`ds4_gpu_tensor_write_queued`: the bytes are
  staged in a buffer of their own and copied in order with the kernels), and a write through
  `ds4_gpu_tensor_contents` waits first (`ds4_gpu_wait_committed`). The kernels and their
  order are the waiting sweep's, so the bits are. DeepSeek V4.1's prefill sweep runs that way
  on one machine without SSD streaming (`DS4_METAL_DISABLE_V41_PREFILL_PIPELINE=1` keeps every
  wait); its first layer's selection reset, an image prompt's mask, a pipeline stage's input
  rows, the Engram rows read on the host and the second Engram prefetch still wait.
  DeepSeek V4's layer-major prefill (`metal_graph_prefill_layer_major_body`) still waits at
  each layer.

## What the current checks catch, and what they miss

| Check | Catches | Misses |
|---|---|---|
| Golden runs: every family's greedy text, byte for byte, against the last recorded set | Any change in the arithmetic on the paths it runs: the strongest check for a refactor | Short prompts only (~128 tokens): long-context and chunked-prefill paths are not run |
| Long-path gate: a ~12K-token chat per family (`scripts/long-path-gate.py`) | A crash, a prompt not read whole, a large quality drop | It fails only a score more than 25% from the anchor, a broken path; a small real loss passes |
| Long-fixture score | Quality lost over a long text | A tolerance band, not exactness |
| Speculation identity: drafted text equals one-token text | An inexact verify kernel (it found the 2026-10-15 gate/up rounding) | Within one configuration only, greedy only |
| Kernel tests (`make test-*`, e.g. the Qwen kernel tests) | A rewritten kernel's output, bit for bit, against the old | Only kernels someone wrote a test for |

Not covered by any check today: sampled (non-greedy) output, tool calls, vision input,
contexts past 32K.

## Before the refactor starts: extend the golden set

The refactor's bar is "nothing changes": the same text, byte for byte, at every length,
not a score within tolerance. A tolerance is only for a change meant to change the
arithmetic (a new quantization, a new kernel order under the speculation exception).

1. Add golden prompts at 8K and 32K per family, so chunked prefill and long attention run.
2. Record the engine's per-layer hashes (`--debug-hash`) with each text, so a difference
   names the layer that made it.
3. Record each family on one machine and on the pair (each configuration has its own text).
4. The finished plan (or phase) reproduces all of them exactly before it lands.

## How often to test: this is a plan, not one feature

The refactor is many operations moved over. It is not tested like a single change.

1. Every operation, while coding: kernel tests (`make test-*`) compare the shared operation
   bit for bit with each family's old one on synthetic data. No model loaded, seconds.
   Because the bar is bit-exact, this is what proves each move.
2. Once, when the plan (or a phase of it, e.g. all of prefill's matmuls) is done: the
   extended golden set for every family, then the speed comparison against oMLX and the
   long-path gate. One batch.
No model-loading queue per operation, per edit or per 1-2% tweak.
What testing late could miss is covered as CONTRIBUTING.md says ("Test a feature when it is done"):
kernel tests at real shapes, every row count and rank split, with poisoned buffers; phases
of one operation or area; per-layer hashes in the golden set; a failing check rerun alone.

## Open questions for the operator

- Order of operations: matrix multiply first (biggest speed gap), or the MoE step?
- Whether the pair's tensor-parallel gates belong in the shared layer or stay beside it.

## The exact combine

`kernel_core_moe_reduce_norm`, the per-expert-norm combine Muse Spark runs,
sums its terms as 64-bit integers at 2^-40 and writes either the float
(one machine) or the integer partial (a tensor rank's slots). A sum of
integers is the same in any order, so the ranks' partials added by the
gate, or by the transport at three ranks and more
(`ds4_tp_set_payload_i64`), are the single machine's sum bit for bit;
`ds4_gpu_core_moe_exact_add_tensor` adds two partials and
`ds4_gpu_core_moe_exact_to_f32_tensor` turns the sum into the float. The
clamp on a term is 2^22, not an accumulator bound. Muse's finite inputs
are bounded by its own arithmetic: the per-expert normalization limits
a coordinate to about the square root of the latent width (at most 64),
and the nonnegative router weights sum to at most one before float
rounding. Dividing the slots among ranks does not increase the number of
terms. The list builder sorts each expert's list so a token's tile follows
the routing alone. Both came from the tensor split's
kernel test (`test_tp_ffn_partials`), which compares the ranks' partials
with the whole bit for bit on rows and on tiles.

For HY4-Flash the Q4_K, Q6_K and Q8_0 pair down kernels skip invalid and
non-owned slots, finish each expert's dot, then round its weighted value
to a 2^-40 integer after clamping at ±2^22. The grouped path and the NAX
path use the same term in `kernel_core_moe_exact_slot_sum`. There are at
most 16 selected slots in total, not 16 per rank; all 16 may be owned by
one rank. A term is at most 2^62 in integer magnitude, so a Q6_K four-way
slot split can reach ±2^64 in one lane's partial and any prefix, rank
subtotal or global sum can reach ±2^66.

`DS4_GPU_MOE_SUM_COMPACT` stores each row as unsigned 64-bit lows followed
by signed 8-bit highs; an element denotes `high * 2^64 + low`. The row
stride is nine bytes per element, rounded up to a multiple of eight.
In HY4 every intermediate high is in [-4, 4]. Unsigned low-word addition
wraps and carries once into the signed high; no term or subtotal is
clamped again and cancellation can recover the least significant bit.
`ds4_gpu_core_moe_exact_add_compact_tensor` does the same for two rank
partials. `ds4_gpu_core_moe_exact_to_f32_compact_tensor` converts once,
after summation; in the old signed range it uses the old cast, and outside
it rounds the full integer to a float significand, ties to even, before
applying 2^-40. Float and legacy scalar-integer callers do not opt into
the compact row. The low word alone is not an integer subtotal outside
the old signed range.

For `ds4_gpu_core_moe_mm_exact_tensor`, the NAX gate/up tile writes sorted
half SwiGLU rows for the down tile. For Q4_K weights (`DS4_CORE_MOE_EXACT_NAX_ROUTED`,
default `1` for 64-row routed tiles, `2` for 128-row routed tiles, `3` for
double-buffered `naxsg_pair`/`naxsg_db`, `0` for `naxsg_q4kv`), gate/up runs
`kernel_core_moe_routed_mid_q4k` (writing sorted half rows only, skipping
the unused unsorted float/half copies) and down runs
`kernel_core_moe_routed_down_q4k` reusing the same tile list, falling back
to `kernel_core_moe_mm_mid_naxsg_pair` / `kernel_core_moe_mm_down_naxsg_db` and
the generic `naxsg` kernels for non-Q4_K layouts. The selection is independent
of `n_tokens` and device model so chunk sizes and multi-rank splits stay
bit-identical. Each rank lists only its owned slots; the exact
sum skips invalid and unowned IDs before reading the partials.

The float Q6_K and Q8_0 downs and the Q8_0 gate/up kernel skip
non-owned slots and index by `expert - tp_expert_base` too, since the host
binds each expert buffer at the rank's first expert. The Q8_0 kernels take a
block's dot from `core_q8_0_block_dot` (`core/core_matvec.metal`), the helper
the Q8_0 matvec and the shared gate/up use. `ds4_gpu_core_moe_pair_runs_types`
says which gate, up and down types the pair kernels run; HY4-Flash's loader
asks it and narrows to its two builds. Its kernel test
(`ds4/tests/test_hy4_kernels.c`, `make test-hy4-kernels`) runs 512 experts at
top 16 in the 1536 latent for Q4_K gate/up with Q4_K or Q6_K down and Q8_0
for all three: two and three ranks' integer partials sum to one machine's bit
for bit at 1, 5, 64 and 1,024 rows; each rank's float partial equals one
machine's with the other ranks' weights at zero at 1, 5, 64 and 128 rows and
in decode; owned gate/up rows equal one machine's and foreign ones keep their
poison. One machine's float pairs and the ranks' float sum are held to a
double reference built from the arena's own dequantized weights within 1e-4,
and within 2e-3 at 128 rows, where the grouped pass keeps gate/up rows in half
precision (measured 3.3e-4 to 7.9e-4).
The compact tests keep the old scalar digests and compare the paired,
grouped and NAX producers with the old in-range integers. A separate
128-bit reference covers both signed limits and cancellation at one, two
and three ranks, including the native four-row pair shape; the converter
also covers nonzero low bits at wide float midpoints and poisoned row
padding and output guards.
It prints digests of the per-row float pairs and the integer sums;
`--write-digests FILE` writes them and `--digests FILE` compares a run with
them, so two devices can be held to each other, while the default run passes
or fails on its own checks. Its attention cases run the window and the sparse
paths against a double reference within 1e-5.

`ds4_gpu_core_moe_pair_batch_tail_tensor` (2026-11-22) is the integer pair
path with two small dispatches riding in it, by the rule that work hidden
under a long dispatch goes in as more threadgroups of it. The HY4-Flash 8K
decode timeline on the M5 Max (measure18) had `kernel_core_moe_exact_to_f32`
(41 x 3.3 us) and the shared expert's `kernel_swiglu_flat_f32` (41 x 3.4 us)
a token, each a dispatch at the floor. With a `ds4_gpu_moe_tail` naming a
float output, the down runs `kernel_core_moe_q4_K_down_simd_i64_f32`,
`_q6_K_down_i64_f32`, `_q6_K_down_i64_slots_f32` or `_q8_0_down_i64_f32`:
the same template bodies, which at every place they write a row's integer sum
(the Q4_K balanced and generic paths, the Q6_K slot reduction and its one
simdgroup) can also write its float by the same conversion as the separate
kernel (`core_moe_pair_exact_store`). With a shared gate, up and
output, the Q4_K pair runs `kernel_core_moe_q4_K_pair_swiglu2_tail_f32` or
`_swiglu4_tail_f32`: one 64-thread threadgroup per 64 shared values after the
pair's own, at slot 0 and token 0, computing `core_swiglu_flat_value`, the
function `kernel_swiglu_flat_f32` now calls, at clamp 0 and weight 1. The
integer sums and the expert rows are unchanged, the float sum and the shared
value are the separate kernels' bits. On one machine only (a rank's partials
are summed across ranks before the conversion), never under a rounding
bracket, and not on the stream-address, grouped, pair-major or non-Q4_K gate
paths: there the entry runs the convert and the SwiGLU as their own
dispatches after it, so a caller gets the same outputs either way.
`test_pair_tail` holds both to the separate dispatches bit for bit at 1 and
5 rows, Q4_K with Q4_K and Q6_K downs and the Q8_0 build, slots on and off,
outputs poisoned. Only HY4-Flash calls it; `kernel_swiglu_flat_f32` itself
(every family's flat SwiGLU) now calls the shared function and computes the
same expressions.

Rows of six Q4_K blocks (HY4-Flash's 1,536-wide experts; any block count
that is 2 mod 4) would leave two of a simdgroup's four 8-lane groups one
block behind the other two, so there the pair kernel gives each lane group
half the blocks of its rows and the Q4_K int64 down each lane group half the
blocks of one row, each row summed over its sixteen lanes by shuffles. The
Q6_K int64 down splits a row's expert slots over four simdgroups of one
threadgroup (`kernel_core_moe_q6_K_down_i64_slots` and its stream-address
twin, 256 threads, `DS4_METAL_MOE_DOWN_SLOTS`, on by default) and adds the
four integer sums in threadgroup memory, which is the one-simdgroup sum bit
for bit because the terms are integers; `test_pair_exact` holds it to the
one-simdgroup kernel at every row count it runs. For three to eight verify rows
with Q6_K down (`DS4_CORE_MOE_Q6_DOWN_GROUPED`, on by default),
`kernel_core_moe_few_group` groups owned `(token, slot)` pairs by expert into
an indirect dispatch grid, `kernel_core_moe_q6_K_down_grouped_part` unpacks
each expert's Q6_K block once into `half4` weights across up to five tokens per
pass via the shared `core_moe_q6_K_unpacked_acc` helper (bit-exact with
`core_moe_q6_K_down_body`), and `kernel_core_moe_exact_slot_sum_f32` reduces
the partials directly to compact exact and `out_f32`. HY4-Flash also passes
`tail->out_f32` on verify rows so both Q4_K and Q6_K down skip the separate
`kernel_core_moe_exact_to_f32_compact` dispatch. In the 8K decode timelines
on the M5 Max (measure17 against measure18, 2026-11-22) it took the Q6_K
down from 73.7 to 68.3 us a layer; the same split of the Q4_K down measured
50.4 against 50.4, and a pair kernel of eight rows a simdgroup (the input
block read once for four rows instead of two, the same bits) 97.6 against
90.8 us, so neither is kept.

## The indexer's top-k

`ds4_gpu_indexer_topk_tensor` (`core/core_argsort.metal`, `core/ds4_core_elementwise.m`) is one result in four
forms, and its result is the order as well as the set: GLM-5.3's indexed attention runs its online softmax over
the selection in the order the top-k wrote it, so every form gives the same indices in the same places. The order
is the merges' -- value, then run, then place in the run -- and the places of equal values inside a run are what
the runs' bitonic network left there, so a form keeps the network (its shared-memory instance or its shuffle
instance, which make the same exchanges) and changes only how the runs are merged:

- the merges (`DS4_METAL_DISABLE_TOPK_RANK=1`), a pass a doubling;
- the rank kernel: a thread a survivor, binary-searching every other run in device memory;
- the shared rank (`kernel_argsort_rank_shared_f32_i32_desc`), for sixteen rows or fewer whose survivors' scores
  fit the device's threadgroup memory: the sort writes each survivor's score beside its index, and a threadgroup a
  run makes the rank kernel's searches over those scores in threadgroup memory
  (`DS4_METAL_DISABLE_TOPK_RANK_SHARED=1` brings the rank kernel back);
- the selection, from 16,384 entries (`DS4_METAL_TOPK_SELECT_MIN`): a floor under the k-th value, and the
  survivors above it sorted in one threadgroup by the same order.

Every non-causal sort -- a one-pass top-k such as each family's router top-k over its experts, and the runs the
merges and the rank kernel read -- runs the network's shuffle instance (`kernel_argsort_f32_i32_desc_shuffle`), as
the causal sorts and the two forms above already did; `DS4_METAL_DISABLE_TOPK_SHUFFLE=1` brings the
shared-memory instance back. The two make the same exchanges, ties included, so the indices are the same; the
shuffle instance keeps its exchanges below 32 apart in registers instead of a barrier each (antirez/ds4 82aa7e8).

A rank's time is the chain of its searches' dependent loads, not its thread count: each step of the rank kernel
read a run's index and then that index's score. Reading the scores from threadgroup memory takes one load a step,
on chip; the comparisons are the rank kernel's on the same floats. Qwen3.8's radix top-k is not one of these forms:
it writes its picks in index order and clamps negative scores to zero, which suits Qwen3.8's relu'd sums and not
GLM-5.3's or V4's weighted ones. `test-core-indexer-topk` compares the shared rank with the rank kernel and the
merges at GLM-5.3 Flash's pooled widths, ties and the verify rows' -inf tails included, and times the two.

## The indexer's verify-row scores

`ds4_gpu_core_indexer_scores_batch_tensor` scores up to seven query rows (GLM-5.3's verify rows) over 32 heads of
128 with a simdgroup's float4 dot and `simd_sum` a head, then sums the 32 weighted heads in head order. Those two
steps fix the bits; how the simdgroups are laid out does not. Two layouts make them:

- `kernel_core_indexer_scores_rows_direct`: a simdgroup a pooled key, every query row and every head in turn, 32
  times the rows of serial `simd_sum`s in one simdgroup;
- `kernel_core_indexer_scores_rows_heads`: a threadgroup four keys of one query row, a simdgroup eight heads of the
  four keys, the 32 weighted heads written to threadgroup memory and summed by the same shuffle loop in head order
  (`DS4_METAL_DISABLE_INDEXER_ROWS_HEADS=1` brings the row kernel back).

`test-core-indexer-score` compares the two bit for bit at GLM-5.3 Flash's pooled widths, one to seven rows and both
key formats, and times them.

## Repeating an embedding over residual streams

`ds4_gpu_repeat_hc_rows_tensor` writes each input embedding row to every
stream in token-major order. DeepSeek V4 and GLM-5.x use it in their graph
and session-row paths; HY4-Flash uses its F32 form before the first layer
in prefill, one-token decode and batched decode, after placing any image
embeddings. V4.1, Qwen3.8 and Muse Spark do not use this entry point.

## Host operations the families share (2026-11-21)

- `ds4_engram_hash` (`ds4_engram.c`): the rolling n-gram hash of an Engram or per-layer-input table, shaped by
  `ds4_engram_shape` (token map or none, pad and dead ids, whether a dead id cuts the older context, layers,
  n-gram, heads, multipliers, bucket sizes, offsets or their running sum, the output strides). Callers: V4.1
  (`ds4_engram_layout_shape`, `ds41_hash_tokens`, the session batch, the held stage and verify), Qwen3.8
  (`qwen4_ple_step`: no map, the end-of-sequence id both pad and cut, explicit offsets) and HY4-Flash
  (`hy4_engram_ids_build`: a masked or unmapped row is pad without cutting the context, four tables of
  explicit offsets). `make test-engram` holds both rules against a reference.
- `ds4_rows_ahead_pair` (`core/ds4_core_disk_rows.c`): two read-ahead slots keyed by the position each read is for
  (bind, claim, arm, take, join). Callers: Qwen3.8 (`qwen4_family_stage_read_ahead`, `qwen4_slice_ahead_take`) and
  HY4-Flash (`hy4_engram_read_ahead` from its prefill and its `stage.read_ahead`, `hy4_engram_ahead_take`, which keeps
  a slot's rows only when its ids equal the chunk's). HY4 reads through the table's mapping
  (`m->ngram_map + m->ngram_map_delta`, the table need not start on a page) as Qwen3.8 does through its own.
- `ds4_model_ngram_disk_tables` (`ds4.c`): Qwen3.8 and HY4-Flash expose the GGUF's disk-only
  n-gram tensor as table zero to tensor workers. Its validated GGUF byte size gives the
  stride: two bytes per BF16 value for Qwen3.8 and one per E4M3 value for HY4-Flash.
  V4.1 has multiple external tables and supplies its own descriptors.
- `ds4_e4m3fn_value` (`core/ds4_core_disk_rows.c`): one E4M3 byte to float on the CPU (sign, subnormals, exponent 15
  as a number: 0x7f reads 480). Callers: the DeepSeek KV quantizer (`dsv4_e4m3fn_dequant_cpu`, `ds4.c`), the KV pack
  table (`kvpack_e4m3_init`, `core/ds4_core_kvpack.c`), V4.1's Engram BF16 table (`engram_bf16`, which refuses 0x7f
  first) and HY4-Flash's Engram rows (`hy4_engram_decode_block`, which refuses 0x7f and 0xff with `EDOM`). The
  distributed wire decoder (`dist_f8_e4m3_to_f32`, `ds4_distributed.c`) is not one of them: it reads exponent 15 as
  240, the most its saturating encoder writes, so its values differ from this decoder's there.
- `kernel_core_head_rowdot_rows` (`core_attention.metal`, with `core_head_rowdot`, `core_quant_dot_row_dev_f32`,
  `core_q8_0_dot_row_dev_f32` and `ds4_metal_args_core_head_rowdot`, moved bit for bit from GLM-5.3's
  `kernel_glm_qk_lowrank_q8_0_rows` and its helpers: each head's matrix times that head's slice of every row, one
  serial dot an output): GLM-5.3's session rows (`kernel_glm_qk_lowrank_q8_0`, `_glm52`, `_glm52_sg` and `_batch`
  keep their own dispatch and take the helpers and the argument struct), and through
  `ds4_gpu_core_head_rowdot_rows_tensor` (`ds4_core_attention.m`, a head range bound by buffer offsets) HY4-Flash's
  absorbed query (`attn_k_b`) and value (`attn_v_b`) products, prefill, decode and the DFly2 drafter. For a Q8_0
  weight whose width is a multiple of 32 that entry runs `kernel_core_head_rowdot_sg_q8_0` instead: one simdgroup
  per two outputs (a threadgroup of four takes eight, the last one fewer when the output count is not a multiple of
  eight), eight lanes a block, each lane four quants against four query floats, a lane's blocks four apart in
  order, then `simd_sum`. The one-serial-dot-a-thread kernel read each thread's own weight row, 3.3 ms of a 35 ms
  HY4 decode step on the M5 Max (~170 GB/s over 0.56 GB); a lane a quant took 2.0 ms of a 28 ms step, each
  simdgroup walking 6 or 16 blocks one after another. Eight outputs a simdgroup with the query value read once per
  block was slower (3.3 ms of a 31 ms step, a quarter of the threadgroups) and went back.
  Each output depends only on its own row and head, so a row is the same bits alone and in a batch and in any head
  run (`tests/test_hy4_kernels`, `test_head_rowdot`, with a 203-output case for the partial group).
  Four or eight outputs a simdgroup, each lane loading every output's block before their arithmetic, were tried
  (2026-11-22) and not kept: on the M5 Max 8K decode timelines the two-output kernel ran k_b 20.0 us (64 heads) and
  12.0 (32) and v_b 16.6 and 11.0 a call (measure18), against 22.6, 13.4, 22.8 and 17.8 at two outputs in that body
  and 30.3 / 18.5 (k_b with q's rope riding) and 30.4 / 17.9 (v_b with the gate riding) at four (measure19), where
  the separate rope and gate_mul cost 3.8 and 3.3 us.
  For two or more rows on Q8_0 (`DS4_CORE_HEAD_ROWDOT_ROWS`, default on; `=0` keeps the grid.z one-row kernel),
  `ds4_gpu_core_head_rowdot_rows_tensor` and `ds4_gpu_hy4_rowdot_gate_tensor` tile rows in chunks of up to 8 using
  `kernel_core_head_rowdot_sg_q8_0_t2..t8` and `kernel_hy4_rowdot_gate_t2..t8` (`core_head_rowdot_sg_q8_0_rows_at<R>`):
  each threadgroup loads each Q8_0 block once and accumulates `R` rows in the same lane and `simd_sum` order as the
  one-row kernel (`tests/test_hy4_kernels`, `test_rowdot_gate`: bit-exact for 1..8 and 12 rows at 32 and 64 heads;
  64h x 5 rows 107.6 -> 58.6 us, 1.84x hot in L2 on M5 Max).
- `kernel_core_flash_kv_stage_gather_block_f16` (`core_cpy.metal`),
  `ds4_gpu_attention_decode_heads_gather_block_rows_tensor` and `ds4_gpu_attention_decode_heads_f16_staged_tensor`
  (`ds4_core_attention.m`): stages three KV segments (sliding ring window, gathered sparse compressed rows in F32 or
  packed FP4_E4M3, and a draft block's own unquantized rows) into half-precision flash-attention KV storage once for a
  block of query rows, optionally saving the `[raw | comp]` context slice to a caller buffer so a follow-on attentive
  correction attends over those pre-staged context keys without re-gathering or re-staging. Callers: DeepSeek V4.1
  DFly2 (`ds41_dfly_layer`, `ds41_dfly_draft`). Verified with poisoned buffers against CPU float64 references in
  `tests/test_deepseek41_metal --dfly2`.
- `kernel_core_argmax_prob_gated` (`core_rows.metal`, `ds4_gpu_core_argmax_prob_gated_tensor` in `ds4_core_rows.m`):
  skips the argmax/probability scan when a GPU confidence-stop flag is set. Callers: DeepSeek V4.1 DFly2
  (`ds41_dfly_draft`). Verified with poisoned buffers bit for bit against `kernel_core_argmax_prob` in
  `tests/test_deepseek41_metal --dfly2`.
- `kernel_core_f32_to_bf16_rne` (`core_cpy.metal`, `ds4_gpu_tensor_copy_f32_bf16_rne` in `ds4_core_elementwise.m`)
  and `kernel_add2_bf16_f32` (`core_bin.metal`, `ds4_gpu_add_bf16_tensor` in `ds4_core_elementwise.m`): round F32
  partials to BF16 ties-to-even (matching `tp_f32_to_bf16_rne` in `ds4_tp.c` for N>=3 mesh reduction) and sum two BF16
  buffers directly into F32 without an unpack buffer. Callers: Amazon Ergo TP prefill big gates
  (`DS4_ERGO_TP_BIG_GATE_BF16`). Verified bit for bit with poisoned buffers in `tests/test_core_bf16_copy`.
