# Engine Features

Index of `engine/` capabilities and their owning docs across all six release families (DeepSeek V4.1 Flash, GLM-5.3 Flash, Qwen3.8 Flash Next, Muse Spark Open, HY4-Flash, Amazon Ergo). Authoritative defaults live in `supervisor/defaults.tsv`.

- **Shared GPU layer (`engine/docs/SHARED_GPU_LAYER.md`):** Unified M5 NAX and Metal 3 prefill/MoE/attention/norm/RoPE kernels under `engine/core/`, guarded by `scripts/layer-guard.sh`.
- **Metal runtime (`engine/docs/METAL.md`):** Whole-model mmap-backed Metal graph respecting `iogpu.wired_limit_mb` (falling back to 70% physical RAM).
- **SSD streaming (`engine/docs/SSD_STREAMING.md`):** Explicit routed-expert disk streaming overlapped with resident compute for models larger than RAM.
- **Speculative decoding (`engine/docs/SPECULATIVE_DECODING.md`):** DFly2, DFlash 2, DSpark, and built-in MTP with exact residual sampling (`--mtp-exact-sampling`).
- **Speculative prefill (`engine/docs/SPECULATIVE_PREFILL.md`):** Opt-in native C/Metal Qwen3.5 prompt compression with coding-context protection and frontier fallback.
- **Serving & batching (`engine/docs/SERVER.md`):** OpenAI Chat/Responses and Anthropic Messages APIs, native batched decode (`batchedSession`), disk KV checkpoints, vision inputs, and tool/reasoning sanitization.
- **Distributed execution (`engine/docs/DISTRIBUTED.md`, `docs/NODE_LOSS.md`):** `N >= 2` tensor parallelism (RDMA striped `>= 40 KiB`, TCP fallback), pipeline parallelism, and Co-Prefill helpers with automatic failover.
- **Profiling & gates (`engine/docs/PERFORMANCE.md`, `engine/docs/TESTING.md`):** Metal shader timelines, long-path, speed, and official per-token quality gates.
