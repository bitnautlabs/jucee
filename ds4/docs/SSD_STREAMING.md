# Models Larger Than RAM (SSD Streaming)

Run models exceeding GPU memory by keeping shared layers resident and streaming routed MoE experts from NVMe SSD (`--ssd-streaming`, `--ssd-streaming-cache-experts`, `--ssd-streaming-full-layers`). Defaults live in `supervisor/defaults.tsv` (off by default).

## Tuning & Residency Invariants

- **Start with the automatic budget:** Oversizing the expert cache steals wired memory from non-routed resident weights and triggers paging; generation cache misses hurt latency far more than prefill misses.
- **Residency & seed protection:** Metal residency sets (`DS4_METAL_NO_RESIDENCY=1` disables for diagnostics) and `mlock` gracefully fall back when limits reject pinning. During multi-batch prefill seeds, `ds4_gpu_stream_expert_seed_protect_set` ensures a seed in progress never evicts experts already loaded for earlier batches in the same seed.
- **Admission & exactness:** Persistent full-expert tables are rejected when streaming is active (`test-metal-ssd-experts`), and complete logits must remain identical across cache-size policies (including 1-slot fallback). Keep streamed GGUFs on internal NVMe SSDs.
