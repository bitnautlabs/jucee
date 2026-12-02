# Metal on Apple Silicon

[README](../README.md) | [Getting started](../README.md#start-here)

## Build and run

Install Apple's command-line developer tools if needed:

```sh
xcode-select --install
```

From the repository root:

```sh
make
./download_model.sh ds4f-q2
./ds4
```

The same build supports M3 and M5 Macs. Hardware-specific fast paths are
selected automatically; no environment variable is needed to enable them.
Leave other GPU and memory-heavy applications idle when comparing performance.

## Choose a model

| Memory | Starting point |
| --- | --- |
| 64 GB | Flash Q2 with `--ssd-streaming` |
| 96 GB | Flash Q2; leave room for the context and other applications |
| 128 GB | Flash Q2, or GLM 5.3 Flash Q2 with modest initial context |
| 256 GB | Flash Q4/MXFP4 or GLM 5.3 Flash Q4 |
| 512 GB | Larger models, including PRO Q2 |

Here, Flash means DeepSeek V4 Flash. V4.1 Flash has different memory
requirements; see its [model guide](MODELS.md#deepseek-v41-flash).

These are starting points, not guarantees that every context or session count
will fit. GLM 5.3 Flash Q2 is about 90 GiB before runtime allocations.
Stop other memory-heavy workloads before loading it resident.

A model whose mapped span does not fit the GPU's wired budget never gets a
whole-model residency request: the engine skips residency and the view warmup
so pages fault lazily from disk, and the startup log says so. The wired budget
is an explicitly raised `iogpu.wired_limit_mb` (minus a 2 GiB margin),
otherwise 70% of physical RAM. A ~93 GiB span on a default-limit 128 GB Mac
skips residency for exactly this reason; raising the wired limit opts a larger
span back in, at the cost of pinning those pages.

```sh
./download_model.sh glm53-q2
./ds4 -m gguf/GLM-5.3-Flash-Q2.gguf --ctx 32768
```

For a model larger than RAM, start with automatic cache sizing:

```sh
./ds4 --ssd-streaming
```

See [SSD streaming](SSD_STREAMING.md) before increasing the expert cache.
Do not bypass the memory guard just to make an oversized resident model start.

## Two or more Macs

Two 128 GB Macs can run a larger model fully resident, each holding a share of
every layer. Thunderbolt RDMA is the low-latency option; TCP is also supported.
Follow [tensor parallel setup](DISTRIBUTED.md#tensor-parallelism-between-macs).
Tensor parallelism runs up to eight ranks (`--tp-workers N`), every rank linked
to every other above two; use
[pipeline parallelism](DISTRIBUTED.md#pipeline-parallelism) for capacity beyond
that or for overlapping long prefills.

## Next steps

- [Vision and GLM models](MODELS.md)
- [DSpark and GLM MTP](SPECULATIVE_DECODING.md)
- [Batched serving](SERVER.md#multiple-sessions)
- [Benchmarking](PERFORMANCE.md)

For DeepSeek V4 Flash and PRO, `--power 70` trades throughput for lower
sustained GPU load. V4.1, GLM and Qwen3.8 do not support it yet.
