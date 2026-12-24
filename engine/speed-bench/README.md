# Benchmarking Tools (`engine/speed-bench/`)

Standalone engine microbenchmarks (`ds4-bench`, `metal-*-bench`, `session-concurrency-bench`, `serve_concurrency_bench.py`) and probes (`engine/probes/`). Run any binary or script with `--help` for flags.

## Methodological Rules

- **Real-model speed runs through the installed Jucee app** (`POST /instance`, Benchmark/Compare, `scripts/speed-gate.py`). Synthetic benchmarks (`metal-dense-quant-bench`) prove compute-bound kernel throughput only, never quality or single-buffer decode speed (`engine/docs/PERFORMANCE.md`).
- **A/B ordering & metrics:** Alternate ABBA/BAAB runs after dropping the cold first launch. Separate closed-loop throughput from Poisson-arrival latency (TTFT, TPOT, ITL, E2EL).
- **Flag hygiene:** Never pass `--mtp-timing` alongside `--dspark --mtp-model`, never combine `--ignore-eos` with non-zero `--temperature`, keep diagnostic profiling flags off during throughput runs, and keep `top_k=0` on the full-row path so nucleus/min-p sampling is unbiased.
- **Probes (`engine/probes/`):** Guard live-server probes with `I_CONFIRM_TARGET=1`, never embed raw chat-template control tokens in probe text, and never feed an already-compressed prompt (>32 KiB) back into `--spec-prefill`.
