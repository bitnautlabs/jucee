<p align="center">
  <img src="launcher/Resources/AppIcon.png" alt="Jucee" width="140">
</p>

<h1 align="center">Jucee</h1>

<p align="center"><b>Big, juicy models. Meet your Macs.</b></p>

<p align="center">The easiest way to cluster your Macs for local AI. Add a Mac in a few clicks, then run huge open-weight models on one machine or across Macs of different sizes.</p>

<p align="center">
  <a href="https://github.com/bitnautlabs/jucee/releases/latest"><img src="https://img.shields.io/github/v/release/bitnautlabs/jucee?label=release" alt="Latest release"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache%202.0-blue" alt="License: Apache 2.0"></a>
  <a href="#requirements"><img src="https://img.shields.io/badge/platform-Apple%20Silicon-black?logo=apple" alt="Platform: Apple Silicon"></a>
  <a href="#requirements"><img src="https://img.shields.io/badge/macOS-15%2B-lightgrey" alt="macOS 15 or later"></a>
  <a href="https://github.com/bitnautlabs/jucee/discussions"><img src="https://img.shields.io/github/discussions/bitnautlabs/jucee?label=discussions" alt="GitHub Discussions"></a>
</p>

<p align="center">
  <a href="https://jucee.ai">jucee.ai</a> ·
  <a href="https://jucee.ai/docs/">Docs</a> ·
  <a href="https://jucee.ai/benchmarks/">Community Benchmarks</a>
</p>

<p align="center">
  <img src="docs/images/demo.gif" alt="Jucee in action: add a second Mac, pick the best model for both, download it, and chat with Amazon Ergo running across a Mac Studio and a MacBook Pro" width="880">
</p>

## Features

- **Cluster Macs of any size.** Tensor, Pipeline and Co-Prefill across 2 to 8 Macs. Each Mac takes a share sized to its memory and speed, so a 128 GB MacBook Pro and a 256 GB Mac Studio run one model together.
- **Thunderbolt 5 RDMA** with every cable you plug in, or your regular network. Jucee sets up the ports.
- **Self-healing.** If a Mac sleeps or a cable comes loose, Jucee keeps going on the Macs that are left.
- **Huge open models.** DeepSeek V4.1 Flash, GLM-5.3 Flash, Qwen3.8 Flash Next, Muse Spark Open (816B), HY4-Flash, Amazon Ergo (1.1T) and Mistral 5 Nano, with SSD streaming when a model is bigger than memory.
- **Fast.** Native C and Metal engine, M5 Neural Accelerators, and exact speculative decoding (DFly2, DFlash 2, DSpark, MTP).
- **Works with your tools.** OpenAI and Anthropic APIs for Claude Code, Codex and any compatible client, plus a built-in chat and `omp` coding agent.
- **Private.** Models run on your Macs. No analytics, no telemetry.

## Install

Download the DMG from [jucee.ai](https://jucee.ai) or [Releases](https://github.com/bitnautlabs/jucee/releases/latest), drag **Jucee** to Applications, and open it. Or from Terminal:

```sh
curl -fsSL https://jucee.ai/install.sh | sh
```

The Setup Wizard adds your other Macs and downloads a model that fits.

## Quick start

1. **Add your Macs.** Macs on the same Apple Account join on their own. Others join with **Add machines** (SSH, AirDrop or a 6-digit code).
2. **Download a model.** **Models > Downloads** shows what fits on your Macs.
3. **Launch.** **Auto** picks how to split the model across your Macs.
4. **Connect your tools** to `http://localhost:47291/v1` (or `http://jucee.local:47291/v1` from another device). Anthropic clients use the address without `/v1`. Setup for Claude Code, Codex, Pi and OpenCode: [`engine/docs/CLIENTS.md`](engine/docs/CLIENTS.md).

## Models

All seven download inside Jucee from [huggingface.co/jucee](https://huggingface.co/jucee) and run in every mode.

| Model | Size | Smallest setup |
| --- | --- | --- |
| Mistral 5 Nano | 95B (7B active) | 64 GB + SSD streaming, or 96 GB |
| Qwen3.8 Flash Next | 177B (7.3B active) | 64 GB (Q2) |
| GLM-5.3 Flash | 313B (17.4B active) | 128 GB (Q2) |
| HY4-Flash | 219B (11.6B active) | 128 GB (Q4) |
| DeepSeek V4.1 Flash | 755B (16.8B active) | 128 GB + SSD streaming, or 256 GB |
| Muse Spark Open | 816B (42B active) | 128 GB + SSD streaming, or 256 GB |
| Amazon Ergo | 1.1T (55B active) | 64 GB + SSD streaming, or 384 GB across Macs |

Tiers and sizes: [`SUPPORT_MATRIX.md`](SUPPORT_MATRIX.md).

## Benchmarks

v0.4.0, shipped drafters on. Full results on [Community Benchmarks](https://jucee.ai/benchmarks/).

| Model | Setup | Generation | Prompt |
| --- | --- | ---: | ---: |
| Mistral 5 Nano | 1x Mac Studio M5 Ultra | 182 t/s | 6,395 t/s |
| Qwen3.8 Flash Next (Q4) | 1x Mac Studio M5 Ultra | 155 t/s | 5,370 t/s |
| Qwen3.8 Flash Next (Q4) | 2x Mac Studio, Tensor | 100-149 t/s | 9,626 t/s |
| GLM-5.3 Flash (Q4) | 1x Mac Studio M5 Ultra | 76 t/s | 2,322 t/s |
| DeepSeek V4.1 Flash (MXFP4, 278 GiB) | 2x Mac Studio, Tensor | 73-129 t/s | 4,554 t/s |
| Muse Spark Open (816B) | 1x Mac Studio M5 Ultra | 48 t/s | 920 t/s |
| Amazon Ergo (1.1T) | 2x Mac Studio, Tensor | 55-67 t/s | - |

## Requirements

- Apple Silicon Mac, macOS 15 or later.
- 64 GB minimum (Mistral 5 Nano with SSD streaming, or Qwen3.8 Flash Next Q2). 96 GB or more for coding agents. More memory, or more Macs, fits bigger models.
- 51 GiB to 583 GiB of free SSD space, depending on the model.
- Thunderbolt 5 RDMA needs macOS 26.2 or later.



## Build from source

```sh
make dmg                                   # builds launcher/Jucee.dmg
make -C supervisor test && make -C launcher test
```

More in [`CONTRIBUTING.md`](CONTRIBUTING.md) and the [docs](https://jucee.ai/docs/).

## Contributing

Pull requests and bug reports are welcome: see [`CONTRIBUTING.md`](CONTRIBUTING.md). Questions go to [Discussions](https://github.com/bitnautlabs/jucee/discussions). Security reports: [`SECURITY.md`](SECURITY.md).

## Acknowledgments

Jucee's engine started as DwarfStar (the `ds4` project by Salvatore Sanfilippo and contributors), which builds on `llama.cpp` and GGML. Other third-party code is credited in [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).

## License

Apache 2.0 ([`LICENSE`](LICENSE), [`NOTICE`](NOTICE)). The engine in `engine/` keeps its MIT license ([`engine/LICENSE`](engine/LICENSE)). Jucee, the Jucee logo and the jelly mascot are trademarks of Bitnaut, LLC and are not covered by the Apache License.
