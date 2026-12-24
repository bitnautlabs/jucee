# Models Larger Than RAM (SSD Streaming)

Run models exceeding GPU memory by keeping shared layers resident and streaming routed MoE experts from NVMe SSD (`--ssd-streaming`, `--ssd-streaming-cache-experts`, `--ssd-streaming-full-layers`). Defaults live in `supervisor/defaults.tsv` (off by default).

## Tuning & Residency Invariants

- **Start with the automatic budget:** Oversizing the expert cache steals wired memory from non-routed resident weights and triggers paging; generation cache misses hurt latency far more than prefill misses.
- **Residency & seed protection:** Metal residency sets (`DS4_METAL_NO_RESIDENCY=1` disables for diagnostics) and `mlock` gracefully fall back when limits reject pinning. During multi-batch prefill seeds, `ds4_gpu_stream_expert_seed_protect_set` ensures a seed in progress never evicts experts already loaded for earlier batches in the same seed.
- **Admission & exactness:** Persistent full-expert tables are rejected when streaming is active (`test-metal-ssd-experts`), and complete logits must remain identical across cache-size policies (including 1-slot fallback). Keep streamed GGUFs on internal NVMe SSDs.

## Decode Stall Telemetry (`DS4_SSD_PROFILE=1`)

Opt-in and inert unless the variable is set to a non-zero value. Each host eval step during generation (one plain token, or one K-position speculative verify) logs
`ds4: ssd-profile step=...` with its wall time split into the demand-read wait (`stall_ms`) and everything else (`compute_ms`), the SSD worker-busy time (`busy_ms`),
cache hit rate, demand misses per token (min/mean/max), bytes read, effective NVMe throughput and, for a speculative verify, the verified positions K and accepted tokens.
At the end of a request `ds4: ssd-profile summary ...` reports the request totals, including the speculative miss and ms-per-accepted-token figures.
`stall_pct` is the share of decode wall time spent waiting on SSD demand reads.

## Priority Chunked SSD I/O Coordinator (`DS4_SSD_IO_COORDINATOR=1`)

Gated on `--ssd-streaming` and off by default.

- `DS4_SSD_IO_THREADS` (1-16, default 4): pthread worker pool size.
- `DS4_SSD_IO_CHUNK_BYTES` (64 KiB-64 MiB, default 2 MiB): chunk size of each `pread`.
- `DS4_SSD_IO_NOCACHE=1`: set `F_NOCACHE` on the model file descriptor for an A/B test against the macOS page cache.
- `DS4_SSD_IO_PREFETCH_SLOTS` (1-64, default 16): bounded staging ring of explicit expert buffers.

Demand chunks are always issued before prefetch chunks. A staged prefetch for a layer's real routed expert is promoted to demand and installed by
`ds4_gpu_stream_expert_cache_route_known`; staged prefetches the router did not select are cancelled. Promotion keeps the chunks already read.
Cancellation drops queued chunks and waits for any in-flight chunk before the staging buffer is freed, and staging buffers never evict entries from the main LRU cache.
The explicit prefetch producer is not enabled in this branch; the staging ring stays empty during decode.

`DS4_SSD_PREFILL_PREFETCH` is on by default for V4.1 SSD streaming (`=0` disables it) and replaces the prefill
sweep's per-layer page-in prepare. Per layer it builds three bounded staging arrays (gate, up, down) under the session's
`ssd_streaming_prefill_headroom_bytes` (zero headroom disables it): experts resident in the stream-expert cache are
blitted from their cache slots, while only the uncached experts are read in file-offset order through the
coordinator. The non-expert spans are still page-in'd and mapped, and the staged expert ranges are exposed as model
views using the real model map and offsets so the NAX prefill kernels and `ds41_prefill_seed` see the same weight
identity as before; the staged views are removed after the sweep. Cache seeding is unchanged, so the warm decode
cache is preserved. Two staging slots are used (the headroom is two expert layers), so layer L+1's uncached expert
reads run in the coordinator while the GPU computes layer L. `DS4_SSD_PREFILL_OVERLAP=0` makes the path synchronous
for A/B comparison. If staging fails, the sweep drops back to the un-staged page-in path for the rest of the layer
loop instead of aborting.
