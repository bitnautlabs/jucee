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
