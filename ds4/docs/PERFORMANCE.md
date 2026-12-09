# Performance and Benchmarking

Profiling discipline and measurement pitfalls for `ds4/`. Official regression gates live in `scripts/speed-gate.py` and `scripts/long-path-gate.py`.

## Where and How to Profile

- **Shader timelines:** Capture Metal shader cost graphs from a queue job via `jw.py profile` (`xctrace` / Xcode Metal GPU Capture; decode exports with `clients/xtable.py` and `clients/gpu_busy.py`). For batched changes, capture 1 vs N concurrent requests and target only kernels whose share grows with N.
- **Overhead awareness:** `DS4_METAL_ENCODER_TIMELINE` adds ~20% overhead on small dispatches — use it for relative kernel attribution, never absolute throughput claims. Diagnostic flags (`--mtp-timing`, `DS4_QWEN4_TIMING=2`, `DS4_QWEN4_MOE_PROFILE=1`) perturb speed and must be off for benchmark arms and gates.
- **Isolating TP communication vs compute:** Compare baseline vs `DS4_TP_GATE_NOOP` vs `DS4_TP_GATE_SKIP` (and `DS4_TP_GATE_PROFILE` / `DS4_TP_BIG_GATE_DEBUG=2`) to separate RDMA wait time from GPU kernel time. Diagnostic no-op/skip flags are never valid for quality or long-path runs.
- **External comparisons (e.g. oMLX):** Run strictly one model resident at a time on identical prompts, context, and temperature.

## Measurements That Misled

1. **Single-buffer synthetic decode microbenchmarks:** Looping one weight buffer stays hot in L2/SLC and never predicts real decode speed. Rotate distinct buffers larger than SLC at real active-expert/verify shapes, or measure real-model arms through the app.
2. **Cold first launch:** Page-ins on the first run can depress prefill >12% (`8.67M` page-ins); always warm or drop the first launch and alternate ABBA/BAAB arms.
3. **Unpinned planner splits:** Allowing adaptive TP shares to shift between arms changes throughput by 20–30% unrelated to code changes — pin `pairSplit` on pair arms.
4. **Single-prompt speculative acceptance variance:** Speculative decode acceptance varies wildly across prompts; always measure across the full 48-prompt short set plus long context (`scripts/speed-gate.py`).
5. **MacBook Pro thermal hysteresis:** Back-to-back runs without thermal settle drift latency from ~31 ms to ~48 ms per token.
6. **Apple Silicon `GPU_CLTM` 338–482 MHz clamp:** Cool GPU stuck at P1/P2 under load causes a 3–5× slowdown; sample `IOReport` under active load and reboot the Mac instead of debugging kernels (`scripts/gate_reach.py` detects `gpuClamped`).
7. **Optimizing the fast TP rank:** Speeding up a rank that already waits at the collective gate yields zero end-to-end gain — profile the late rank.
8. **Missing residency sets or lazy paging:** Unpinned memory/residency causes unpredictable stalls unrelated to ALU throughput.
9. **Truncated `top_k` sampling bias:** `top_k=0` must stay on the full-row path because pre-truncating candidates distorts nucleus/min-p sampling.

## Measured Metal Decode Levers

Single-row and speculative Metal decode levers evaluated via ABBA arms on M5 Ultra at 4K/16K/32K context (256 tokens, 2 reps; all 12/12 prompts bit-exact `textsEqual`):

- **Kept (Qwen3.8 Q4_K, combined +4.4% plain `77.2/76.7/76.5 -> 80.7/80.1/79.8 t/s`, +4.7% drafted MTP `123.7/124.4/117.8 -> 129.5/130.3/123.1 t/s`):**
  - F32 `core_row_dot` 4x unroll (`ds4/core/core_moe_mv.metal`, default on; rollback `DS4_METAL_DISABLE_F32_ROW_DOT_UNROLL=1`): +1.05% to +1.08% plain (-0.14 ms/tok).
  - GQA wide-head merge 16-at-a-time (`ds4/core/core_gqa_attention.metal`, `ds4/models/qwen4/qwen4.metal`, default on; rollback `DS4_METAL_DISABLE_GQA_MERGE_MAX16=1`): +0.78% to +1.04% plain (-0.11 to -0.13 ms/tok).
  - GQA 6x2 decode tile (`ds4/core/core_gqa_attention.metal`, `ds4/models/qwen4/qwen4.metal`, default on M5 / opt-in elsewhere; rollback `DS4_METAL_DISABLE_GQA_TILE_6X2=1`): +1.95% to +2.26% drafted MTP verify (-0.35 ms/step).
  - HC norm 8-ahead + inject 16-ahead preload (`ds4/models/qwen4/qwen4.metal`, `ds4/core/core_moe.metal`, default on; rollback `DS4_METAL_DISABLE_HC_PRELOAD=1`): +2.41% to +2.62% plain (-0.31 to -0.33 ms/tok).
- **Kept (DeepSeek V4.1 Q2, plain 16K/32K `56.4/55.4 -> 58.0/57.7 t/s`, drafted flat `-0.06% to -0.30%`):**
  - Radix top-512 indexer select at `n_comp >= 16384` (`ds4/core/core_argsort.metal`, `ds4/core/ds4_core_elementwise.m`, default on M5 / opt-in elsewhere; rollback `DS4_METAL_DISABLE_V41_TOPK_SELECT=1`): +2.80% @16K and +4.15% @32K vs warm off (+3.46% / +4.53% vs A1+A2 mean; -0.72 to -0.79 ms/tok @32K).
- **Rejected (dropped after ABBA showed no gain or regression):**
  - Qwen3.8 second deferred n-gram flush (`-0.04% to 0.00%`, 0.00 ms).
  - DeepSeek V4.1 wide FP4 index scorer (`-1.01% @16K / -0.36% @32K` vs existing `rows4`), compact candidate list on top of wide scorer (`-0.14% to -0.26%`), skip layer-20 candidate selection at `blocks <= 2048` (`-0.48% to -0.71%`), and fused index-q RoPE + FP4 quantize (`+0.05% to +0.18%`, 0.01-0.03 ms noise).
