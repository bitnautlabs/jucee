# Engine Features

Index of `ds4/` capabilities and their owning docs across all six release families (DeepSeek V4.1 Flash, GLM-5.3 Flash, Qwen3.8 Flash Next, Muse Spark Open, HY4-Flash, Amazon Ergo). Authoritative defaults live in `supervisor/defaults.tsv`.

- **Shared GPU layer (`ds4/docs/SHARED_GPU_LAYER.md`):** Unified M5 NAX and Metal 3 prefill/MoE/attention/norm/RoPE kernels under `ds4/core/`, guarded by `scripts/layer-guard.sh`.
- **Metal runtime (`ds4/docs/METAL.md`):** Whole-model mmap-backed Metal graph respecting `iogpu.wired_limit_mb` (falling back to 70% physical RAM).
- **SSD streaming (`ds4/docs/SSD_STREAMING.md`):** Explicit routed-expert disk streaming overlapped with resident compute for models larger than RAM.
- **Speculative decoding (`ds4/docs/SPECULATIVE_DECODING.md`):** DFly2, DFlash 2, DSpark, and built-in MTP with exact residual sampling (`--mtp-exact-sampling`).
- **Speculative prefill (`ds4/docs/SPECULATIVE_PREFILL.md`):** Opt-in native C/Metal Qwen3.5 prompt compression with coding-context protection and frontier fallback.
- **Serving & batching (`ds4/docs/SERVER.md`):** OpenAI Chat/Responses and Anthropic Messages APIs, native batched decode (`batchedSession`), disk KV checkpoints, vision inputs, and tool/reasoning sanitization.
- **Distributed execution (`ds4/docs/DISTRIBUTED.md`, `docs/NODE_LOSS.md`):** `N >= 2` tensor parallelism (RDMA striped `>= 40 KiB`, TCP fallback), pipeline parallelism, and Co-Prefill helpers with automatic failover.
- **Profiling & gates (`ds4/docs/PERFORMANCE.md`, `ds4/docs/TESTING.md`):** Metal shader timelines, long-path, speed, and official per-token quality gates.
