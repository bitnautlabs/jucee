# Models Larger Than RAM

[README](../README.md)

Use resident inference when the model and runtime fit: it is faster.
SSD streaming keeps a bounded cache of routed experts and reads missing
experts from the GGUF. It trades speed for capacity; it does not remove the
memory needed for other weights, activations, scratch, and the context.

Metal supports streaming for DeepSeek, GLM, Muse Spark, and HY4 Flash. Do not
infer support for every model and tensor layout from the existence of the flag.
Muse Spark keeps its dense tensors resident and takes its routed experts
from the cache by GPU address, a chunk's experts seeded before the layer's
expert step; a 128 GB Mac runs the 816B file alone that way.

## Start with the automatic budget

```sh
./ds4 -m ds4flash.gguf --ssd-streaming
```

The startup report shows the effective cache, resident layers where applicable,
and memory requirements. Prefer the automatic budget for a first run. Use a
local SSD and leave memory for the OS and other applications.

Examples:

```sh
# Flash Q2 on a smaller Mac.
./download_model.sh ds4f-q2
./ds4 --ssd-streaming --ctx 32768 --nothink

# GLM 5.3 Flash Q4 on a 128 GB Mac.
./download_model.sh glm53-q4
./ds4 --ssd-streaming --ctx 4096

# PRO Q2 on a 128 GB Mac (parked this release; downloaded by hand): usable for inspection, but slow.
./download_model.sh pro-q2-imatrix
./ds4 --ssd-streaming --ctx 32768 --nothink
```

Generation is usually more sensitive to cache misses than prefill. A large
model that starts successfully can still be too slow for interactive work.
Use a short generation before committing to a long task.

## The cache and the GPU's residency

The cache's slabs are wired on the CPU (`mlock`) and declared to the GPU
in a residency set of their own, each slab as it is created; in streaming
mode the dense spans' views join the model's set too. Before that
(2026-10-19) a streaming launch in the minutes after a process that had
held the whole file resident exited decoded at 0.46-0.65 t/s against
9-15 t/s otherwise, on the same build, prompt and budget: the engine's
counters were the same in both states (Muse Spark on the Studio, hit rate
0.96, no evictions, each expert loaded once), and a sample of the engine in
the slow state put 96% of the eval thread in `waitUntilCompleted` for each
layer's batch with the SSD readers idle, so the GPU itself ran slowly while
the driver found the 185 GiB of slabs lazily and gave back the exited
process's 210 GiB. `DS4_METAL_NO_RESIDENCY=1` leaves both sets off; the
A/B is a resident launch stopped and a streaming launch right after it,
with and without the switch.

 On
the MacBook Pro alone (2026-10-19), Muse Spark's expert cache held 6,252
experts (75.6 GiB), less than two layers' worth: the second prefill chunk
lost layer 29's expert 195 before the dispatch read it, and a decode token
lost two of its eight. Protecting the whole seed from the global prune
changed nothing, because the evictions happened inside the seed: the
reusable-buffer pickers that make room for each batch of six were handed
only that batch's ids, and evicted experts the same seed had loaded
earlier. A seed in progress registers its whole id list
(`ds4_gpu_stream_expert_seed_protect_set`), and the one protection test
every eviction path consults honours it
(`ds4_gpu_stream_expert_cache_entry_protected`); after that, the MacBook
Pro streamed the 8K golden prompt to the Studio's golden text.

## Adjusting the cache

To leave more room for context or other sessions:

```sh
./ds4 --ssd-streaming --ssd-streaming-cache-experts 32GB
```

A byte budget is a target, not a guaranteed allocation. DwarfStar reserves
routed-prefill headroom and fits the cache to the remaining model, graph,
context, and backend budget. The effective value may be smaller than requested.
Non-routed weights and KV state are additional to that expert-cache budget.

HY4 Flash caches the experts selected by the current rows when they fit.
When they cannot fit—even when the cache budget is smaller than one expert
slot—Metal retires the cache and reads one selected expert at a time. The
runtime reserves room for one such expert's mapped pages and its exact
sum scratch separately from the requested slot count.

A plain number, such as `--ssd-streaming-cache-experts 4000`, requests dynamic
expert slots rather than a byte budget. It is also subject to memory limits.

By default, GLM spends the cache budget on selected experts across all layers.
`--ssd-streaming-full-layers N` reserves full routed prefix layers instead.
Metal also keeps the non-routed weights resident when it can; they are needed
by every token, and paging them back in delays generation after a prompt.
An oversized expert cache can displace those weights and slow decoding.
More cache helps only while the rest of the working set still fits.

More context and more server sessions consume more memory. Metal GLM budgeting
includes planned and already resident sessions; a request can still be refused
when its mandatory allocations cannot fit. Disabling the memory guard is not
a remedy for insufficient RAM.

Leave expert preloading enabled for normal use. `--ssd-streaming-cold` and
`--ssd-streaming-preload-experts N` are mainly useful for controlled measurements.
See [benchmarking](PERFORMANCE.md) and the [release QA guide](../QA_BEFORE_RELEASES.md).

## Short appends

Caching short tool-result prompts pays under streaming. Measured on the
M5 Max, 2026-09-06, with full GLM 5.3 IQ2_XXS, an 8K context and a
61.35 GiB effective expert cache: a 16-token append fell from 30.8 to
2.9 seconds, and generation afterward rose from 4.09 to 5.11 t/s
(three-run medians, 64 generated tokens), with every compared logit and
generated text identical. It was a short-append gain, not an equivalent
gain in initial prefill or every generation workload.
