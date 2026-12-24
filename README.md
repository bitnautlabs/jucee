<p align="center">
  <img src="launcher/Resources/AppIcon.png" alt="Jucee" width="140">
</p>

<h1 align="center">Jucee</h1>

<p align="center"><b>Cluster your Macs for local AI in a few clicks, even when they don't match.</b></p>

<p align="center">
  <a href="https://github.com/bitnautlabs/jucee/actions/workflows/ci.yml"><img src="https://github.com/bitnautlabs/jucee/actions/workflows/ci.yml/badge.svg?branch=main" alt="CI"></a>
  <a href="https://github.com/bitnautlabs/jucee/releases/latest"><img src="https://img.shields.io/github/v/release/bitnautlabs/jucee?label=release" alt="Latest release"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache%202.0-blue" alt="License: Apache 2.0"></a>
  <a href="#requirements"><img src="https://img.shields.io/badge/platform-Apple%20Silicon-black?logo=apple" alt="Platform: Apple Silicon"></a>
  <a href="#requirements"><img src="https://img.shields.io/badge/macOS-15%2B-lightgrey" alt="macOS 15 or later"></a>
  <a href="https://github.com/bitnautlabs/jucee/discussions"><img src="https://img.shields.io/github/discussions/bitnautlabs/jucee?label=discussions" alt="GitHub Discussions"></a>
</p>

<p align="center">
  <a href="https://jucee.ai">jucee.ai</a> ·
  <a href="https://jucee.ai/benchmarks/">Community Benchmarks</a> ·
  <a href="#install">Install</a> ·
  <a href="#quick-start">Quick start</a> ·
  <a href="#benchmarks">Benchmarks</a> ·
  <a href="#supported-models">Models</a> ·
  <a href="https://jucee.ai/docs/">Docs</a>
</p>

<p align="center">
  <img src="docs/images/demo.gif" alt="Jucee in action: add a second Mac, pick the best model for both, download it, and chat with Amazon Ergo running across a Mac Studio and a MacBook Pro" width="880">
</p>

> **Why Jucee exists:** we wanted a 256 GB Mac Studio and a 128 GB MacBook Pro
> to run one big model together, and the tools we tried split it 50/50 and ran
> the smaller Mac out of memory. Jucee sizes each Mac's share to what it can
> hold, runs on native C and Metal, lives in one menu bar app, and keeps every
> prompt 100% local.

- **Cluster mismatched Macs.** Asymmetric Tensor & Expert Parallelism,
  Pipeline and Co-Prefill over Thunderbolt 5 RDMA or your regular network, with
  automatic failover if a Mac drops.
- **Run huge open models.** GLM-5.3 Flash, Qwen3.8 Flash Next, Muse Spark Open
  (816B), DeepSeek V4.1 Flash, HY4-Flash and Amazon Ergo (1.1T), with SSD
  streaming when a model is bigger than memory.
- **Drop-in for your tools.** Chat in the console, code with the built-in `omp`
  agent, or point Claude Code, Codex and any OpenAI or Anthropic client at
  Jucee's local API.
- **No cloud, no command line.** Drag one app to Applications, follow the
  Setup Wizard, and your prompts and answers never leave your Macs.

## Install

1. Download the latest release from [jucee.ai](https://jucee.ai) or
   [GitHub Releases](https://github.com/bitnautlabs/jucee/releases/latest).
2. Open the DMG and drag **Jucee** to Applications.
3. Open Jucee. Its icon appears in the menu bar and the Setup Wizard opens.

Or do steps 1 and 2 from Terminal:

```sh
curl -fsSL https://jucee.ai/install.sh | sh
```

Install Jucee on your other Macs the same way, or let the Setup Wizard do it
for you. Check [Requirements](#requirements) for memory and disk space.

> [!WARNING]
> Out of the box, a Mac that isn't in a cluster lets anyone on your network use
> its console and API with no password. On a network you don't fully trust (a
> café, a shared office), set an API key in **Engine settings**, or add your Macs
> to a cluster. Traffic is plain HTTP, not encrypted. See
> [`SECURITY.md`](SECURITY.md).

## Quick start

1. **Add your Macs.** Macs on the same Apple Account join on their own. For any
   other Mac, click **Add machines** on the Topology screen and pick SSH,
   AirDrop or a 6-digit code ([`docs/CLUSTER.md`](docs/CLUSTER.md)).
2. **Download a model.** The Setup Wizard, or **Models → Downloads**, shows
   which models fit on your Macs and downloads each one with its drafter and
   vision encoder. Already have a supported GGUF file? Use **Add model**.
3. **Click Launch.** **Auto** picks the run mode and how to split the model
   across your Macs. If it doesn't fit, the plan tells you why and offers SSD
   streaming (all six model families; Qwen3.8 Flash Next on one Mac).
4. **Connect your tools.** Chat in the **Chat** tab, click **Open project in
   omp** for the built-in coding agent, or point any OpenAI-compatible app at:

   ```
   http://localhost:47291/v1        # on the same Mac
   http://jucee.local:47291/v1      # from another device on your network
   ```

   Anthropic clients such as Claude Code use the address without `/v1`.

<details>
<summary><b>Claude Code and Codex setup</b></summary>

Point every Claude Code model role at the model you launched:

```sh
env -u ANTHROPIC_API_KEY \
  ANTHROPIC_BASE_URL=http://localhost:47291 \
  ANTHROPIC_AUTH_TOKEN=jucee-local \
  ANTHROPIC_MODEL=qwen38-q4k \
  ANTHROPIC_DEFAULT_SONNET_MODEL=qwen38-q4k \
  ANTHROPIC_DEFAULT_HAIKU_MODEL=qwen38-q4k \
  ANTHROPIC_DEFAULT_OPUS_MODEL=qwen38-q4k \
  CLAUDE_CODE_SUBAGENT_MODEL=qwen38-q4k \
  claude
```

Replace `qwen38-q4k` with your model's id: its download name in
[`SUPPORT_MATRIX.md`](SUPPORT_MATRIX.md) (for example `glm53-q2` or
`hy4-flash-q4km`), or any name `curl -s http://localhost:47291/v1/models`
lists. Every role has to name the model you run: a request that names another
model is refused or loads that model instead. For Codex, add a `jucee` provider
to `~/.codex/config.toml` and run
`codex --model qwen38-q4k -c model_provider=jucee`. Once your Macs form a
cluster, other devices need the cluster's API key from **Engine settings**.
Full setup for Claude Code, Codex, Pi and OpenCode:
[`engine/docs/CLIENTS.md`](engine/docs/CLIENTS.md).

</details>

To reopen the console, click the Jucee icon in the menu bar and choose **Open
Console**. Other devices can open `http://jucee.local:47291`.

## Benchmarks

> [!TIP]
> Newer runs from v0.3.0 and later, on many more Macs, are on
> **[Community Benchmarks](https://jucee.ai/benchmarks/)**.

The numbers below are the v0.1.0 launch runs from November 29, 2026 (the
GLM-5.3 Flash Pipeline row on November 27), on a **Mac Studio (M5 Ultra,
256 GB)** and a **MacBook Pro (M5 Max, 128 GB)**, compared with exo 0.3.70 and
with DwarfStar (`main` at `b3f50180`), the project Jucee's engine grew out of.
**Generation** is how fast the model writes, **prompt** is how fast it reads
your input, both in tokens per second. Each run started with no cached prompt
and wrote 128 tokens (in the GLM-5.3 Flash Pipeline row, Jucee wrote 256 and
exo 128), with the default drafters on. Two-Mac runs used Thunderbolt 5 RDMA.

| Model | Setup | Prompt length | Jucee v0.1.0 | Compared with |
| --- | --- | --- | --- | --- |
| **GLM-5.3 Flash** (Q4) | Studio + MacBook Pro, Tensor | 32K | **71.0** generation · 2,025 prompt | exo, Tensor: **ran out of memory and crashed at 4K** (its 50/50 split puts 102 GB on the 128 GB MacBook Pro) |
| **GLM-5.3 Flash** (Q4) | Studio + MacBook Pro, Pipeline | 4K | **64.9** generation · 1,507 prompt (**2.6× faster**) | exo, Pipeline (30 + 15 layers): 25.0 generation · 576 prompt |
| **Qwen3.8 Flash Next** (Q4) | Studio + MacBook Pro, Co-Prefill | 32K | **5,323** prompt · 108.7 generation (**3.3× faster prompt**) | exo, Tensor: 1,620 prompt · 38.8 generation |
| **Qwen3.8 Flash Next** (Q4) | Studio only | 16K | **121.6** generation · 4,864 prompt (**2.8× faster generation, 1.8× faster prompt**) | exo, Studio only: 43.5 generation · 2,693 prompt |
| **GLM-5.3 Flash** (Q4) | Studio only | 16K | **72.5** generation · 2,084 prompt (**2.4× faster generation, 2.5× faster prompt**) | exo, Studio only: 30.0 generation · 823 prompt |
| **GLM-5.3 Flash** (Q4) | Studio only | 19,988 | **71.2** generation · 1,980 prompt (**2.4× faster generation, 3.2× faster prompt**) | DwarfStar, same file with `--mtp`: 29.5 generation · 612 prompt |
| **DeepSeek V4.1 Flash** (Q2) | Studio only | 20,319 | **70.2** generation · 2,193 prompt (**1.2× faster generation, 1.6× faster prompt**) | DwarfStar, same file: 57.4 generation · 1,406 prompt |
| **HY4-Flash** (Q4) | Studio + MacBook Pro, Co-Prefill | 32K | **2,605** prompt · 75.1 generation (**1.2× faster prompt**) | Jucee on the Studio alone: 2,101 prompt · 73.3 generation (exo and DwarfStar do not run this model) |

Also measured:

- **DeepSeek V4.1 Flash** (`MXFP4`, 278.3 GiB in memory, more than either Mac
  holds) ran across the Studio and the MacBook Pro over Thunderbolt 5: 2,209
  tokens/s prompt and 64.8 tokens/s generation with a 16K prompt.
- **Muse Spark Open** (816B, `UD-IQ2_XXS`, DFlash 2 drafter) ran on a single
  256 GB Mac Studio: 807 tokens/s prompt and 35.7 tokens/s generation with a
  32K prompt. exo needs more than one Mac Studio for this model.
- **Amazon Ergo** (1.1T, `Q2`, DSpark drafter) ran across the same two Macs
  over Thunderbolt 5 RDMA on December 5, 2026: 743 tokens/s (prose) and 657
  tokens/s (code) prompt with an 8K prompt, and 34 to 36 tokens/s generation on
  follow-up turns with a 14K prompt.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/images/console-topology-dark.png">
    <img alt="The console's Topology screen: the Macs on one network, the links between them, and each machine's memory" src="docs/images/console-topology-light.png" width="860">
  </picture>
</p>

<details>
<summary><b>More screenshots: Benchmark and Chat</b></summary>
<p align="center">
  <img alt="The console's Benchmark screen with speed and accuracy results" src="docs/images/console-benchmark-dark.png" width="860">
</p>
<p align="center">
  <img alt="The console's Chat screen with the omp coding agent" src="docs/images/console-chat-dark.png" width="860">
</p>
</details>

## Features

### Asymmetric Tensor & Expert Parallelism

Tensor mode splits every layer across your Macs. Jucee **caps each Mac's share
at what its memory can hold**, so the smaller Mac never runs out of memory, and
**balances the work by each Mac's measured speed**, so neither waits on the
other. That is how a 256 GB Mac Studio and a 128 GB MacBook Pro ran DeepSeek
V4.1 Flash `MXFP4` (278 GiB, more than either Mac holds) at 64.8 tokens per
second, while exo's even split of GLM-5.3 Flash crashed the MacBook Pro.
Details: [`engine/docs/FEATURES.md`](engine/docs/FEATURES.md).

### Co-Prefill

A second Mac helps read long prompts. The main Mac runs the model and writes
every answer; the helper only holds the first layers, so it can be a much
smaller Mac. The answer is the same, bit for bit, and if the helper leaves the
main Mac carries on. With a 128 GB MacBook Pro helping a 256 GB Mac Studio,
HY4-Flash read a 32K prompt 24% faster than on the Studio alone.

### Thunderbolt 5 RDMA, with as many cables as you have

With Thunderbolt 5 and macOS 26.2 or later, one Mac sends data straight into
the other's memory. Jucee sets up the ports, turns off Thunderbolt Bridge, and
spreads large transfers across every cable you plug in; Macs without a cable
use your regular network. Turn on RDMA once on each Mac:

- **macOS 27:** System Settings → Privacy & Security → Developer Tools → RDMA
  over Thunderbolt.
- **macOS 26:** start up in Recovery, open Terminal, run `rdma_ctl enable`,
  then restart (Apple's
  [TN3205](https://developer.apple.com/documentation/technotes/tn3205-low-latency-communication-with-rdma-over-thunderbolt)).

**Topology** labels the link RDMA when a run uses it. Details:
[`docs/APP_BUNDLE.md`](docs/APP_BUNDLE.md).

### Self-healing failover

Most multi-Mac launches come with a backup plan for losing each Mac. If a Mac
crashes, sleeps or leaves the network, Jucee notices within about 20 seconds
and relaunches on the Macs that are left, including when the leading Mac is the
one that failed. Four Macs can fall back to three, then two, then one. Pull one
of several Thunderbolt cables and traffic moves to the others without a reload.
Every case: [`docs/NODE_LOSS.md`](docs/NODE_LOSS.md).

### Fast, and more

- **SSD streaming** keeps the busiest weights in memory and reads the rest from
  the SSD, which is how the 816B Muse Spark Open runs on one 128 GB Mac.
- **Speculative decoding** with a drafter for every model (DFly2, DFlash 2,
  DSpark or built-in MTP): the same output, just faster.
- **Neural Accelerators** read prompts faster on M5 Macs.
- **Prompt cache** in memory per open conversation, plus an optional
  **Cache folder** that keeps conversations on disk across restarts.
- **Batched sessions:** one model answers 2 requests at once by default. Raise
  **Batched sessions** in **Engine settings** for coding agents that run
  subagents in parallel; Jucee keeps it to what fits in memory.
- **Built-in benchmarks** for speed and accuracy (MMLU, ARC-Challenge,
  HellaSwag, TruthfulQA, Winogrande, GSM8K) with live GPU clock and temperature.
- **Built-in coding agent:** click **Open project in omp** in the Chat tab
  ([omp](https://github.com/can1357/oh-my-pi); extensions in
  [`clients/`](clients/)).
- **Blends:** save a model, its Macs, run mode and settings, and relaunch it in
  one click. Run a different model on each Mac at the same time.
- **Each helper Mac receives only its share** of the model over your network,
  and keeps it for next time.
- **OpenAI and Anthropic APIs** (`/v1/chat/completions`, `/v1/responses`,
  `/v1/messages`, `/v1/models`), with images and clean tool calls.

### Private

- **Your data stays on your Macs.** The models run on your hardware, and your
  prompts and answers never leave it.
- **No tracking.** Jucee has no analytics or crash reporting, and nothing it
  sends names you or your Macs.
- **It only goes online to:** download models from Hugging Face, check jucee.ai
  (or GitHub) for new versions and optional announcements (silent when offline),
  and, on a Mac signed in to iCloud, keep your encrypted cluster key in your
  private iCloud database. When a benchmark of a model
  from Jucee's catalog finishes, a released Jucee sends the result to Community
  Benchmarks: each Mac's product, chip and memory, the model and the measured
  numbers, without machine names, addresses, file names or prompts, plus a
  random id this Mac made for Community Benchmarks so the board counts each Mac
  once and compares the same Macs across releases. That upload is on by
  default; turn off Upload finished benchmarks in Engine settings to stop it.
  A Jucee you build yourself never sends one by itself, and any Jucee sends one
  when you press Share, after showing you exactly what goes. Macs in a cluster
  talk to each other over your local network.

## Run modes

| Mode | What it does | When to use it |
| --- | --- | --- |
| **Single** | The whole model runs on one Mac. | The model fits on one Mac, or fits with SSD streaming. |
| **Pipeline** | Each Mac holds some of the model's layers, and the work passes from one Mac to the next. | The model is too big for one Mac. Works well over a normal network. |
| **Tensor** | Every layer is split across the Macs, and they read each prompt together. Jucee uses [Asymmetric Tensor & Expert Parallelism](#asymmetric-tensor--expert-parallelism): each Mac gets a share sized to its memory and speed, so a smaller Mac is not overloaded. | You want the most speed from two or more Macs, ideally over Thunderbolt 5. |
| **Co-Prefill** | One Mac runs the model, and a second Mac helps read long prompts faster. The main Mac must hold the whole model; the helper can be smaller. The answer is exactly the same as running on one Mac. | You send long prompts (big documents, large codebases) and have a second Mac. |

## Requirements

- **An Apple Silicon Mac with macOS 15 or later.**
- **64 GB minimum:** the 2-bit Qwen3.8 Flash Next with up to 8,000 tokens of
  context, enough for Chat and short requests.
- **96 GB+ (or several Macs) for coding agents:** Claude Code's system prompt
  and tool definitions alone take roughly 15,000 to 25,000 tokens.
- **128 GB+ for full context:** Qwen3.8 Flash Next (Fresh) runs its full
  262,144-token context. More memory, or more Macs, fits bigger models.
- **SSD space:** 137 GiB (smallest Qwen3.8 Flash Next tier) up to 583 GiB
  (largest Amazon Ergo tier). 137 GiB takes about 20 minutes to download at
  1 Gb/s and over 3 hours at 100 Mb/s.

## Supported models

All six families download inside Jucee from
[huggingface.co/jucee](https://huggingface.co/jucee) with their drafter and
vision encoder, and every model supports all four run modes. A smaller tier
needs less memory but is a little less accurate. "RAM" is memory once loaded,
"dl" is the download size, and "active" is the part used per token, which sets
the speed. "Built-in MTP" means the drafter is part of the model, with nothing
extra to download.

| Model | Parameters | Tiers and size | Recommended memory | Drafter | Vision |
| --- | --- | --- | --- | --- | --- |
| **DeepSeek V4.1 Flash** | 755B (16.8B active) | **Pure** (`MXFP4`, 278 GiB RAM · 467 GiB dl)<br>**Squeezed** (`Q2`, 152 GiB RAM · 341 GiB dl) | 384 GB+ across Macs (for example a 256 GB + 128 GB pair), or a 512 GB Mac<br>256 GB, or 128 GB + SSD streaming | DFly2 (7.5 GiB) | Yes (0.9 GiB) |
| **GLM-5.3 Flash** | 313B (17.4B active) | **Fresh** (`Q4_K` + `Q8_0` attention, 173 GiB RAM · 173.2 GiB dl)<br>**Squeezed** (`Q2`, 90 GiB RAM · 90 GiB dl) | 256 GB, or 128 GB + SSD streaming<br>128 GB | DFly2 (5.5 GiB) + built-in MTP | Yes (1.1 GiB) |
| **HY4-Flash** | 219B (11.6B active) | **Pure** (`Q8_0`, 154 GiB RAM · 213.1 GiB dl)<br>**Fresh** (`Q4_K_M`, 98 GiB RAM · 157 GiB dl) | 256 GB, or two 128 GB Macs<br>128 GB | DFly2 (0.8 GiB) | Yes (1.0 GiB) |
| **Qwen3.8 Flash Next** | 177B (7.3B active) | **Fresh** (`Q4`, 70 GiB RAM · 165.1 GiB dl)<br>**Squeezed** (`Q2`, 42 GiB RAM · 137.1 GiB dl) | 128 GB<br>64 GB (8K context) | Built-in MTP | Yes (0.6 GiB) |
| **Muse Spark Open** | 816B (42B active) | **Fresh** (`MXFP4`, 429 GiB RAM · 429.3 GiB dl)<br>**Squeezed** (`UD-IQ2_XXS`, 210 GiB RAM · 210 GiB dl) | 512 GB, or 128 GB+ with SSD streaming<br>256 GB, or 128 GB + SSD streaming | DFlash 2 (4.4 GiB) | Yes (2.0 GiB) |
| **Amazon Ergo** | 1.1T (55B active) | **Pure** (`MXFP4`, 575 GiB RAM · 583 GiB dl)<br>**Fresh** (`IQ2_XXS / MXFP4`, 421 GiB RAM · 429 GiB dl)<br>**Squeezed** (`Q2`, 319 GiB RAM · 327 GiB dl) | 768 GB+ across Macs, or 128 GB+ with SSD streaming<br>512 GB, 512 GB+ across Macs (for example two 256 GB Macs, Tensor), or 128 GB+ with SSD streaming<br>512 GB, 384 GB+ across Macs (for example 256 GB + 128 GB, Tensor), or 64 GB+ with SSD streaming | DSpark (3.3 GiB) | No |

DeepSeek V4.1 Flash, HY4-Flash, Qwen3.8 Flash Next and Amazon Ergo download
more than they load because their lookup or token-embedding tables stay on the
SSD. Models that download in parts need extra free space while the parts are
joined: 95 GiB for DeepSeek V4.1 Flash Pure, 155 GiB for HY4-Flash Pure,
98 GiB for HY4-Flash Fresh, 45 GiB for Muse Spark Open Fresh, 47 GiB for Muse
Spark Open Squeezed, 45 GiB for Amazon Ergo Fresh, 43 GiB for Amazon Ergo
Squeezed and 43 GiB for Amazon Ergo Pure. Exact file formats and sizes are in
[`SUPPORT_MATRIX.md`](SUPPORT_MATRIX.md).

A 256 GB Mac Studio and a 128 GB MacBook Pro together hold Amazon Ergo's
Squeezed tier (319 GiB) in Tensor mode. The longest context measured on this
pair is 131,072 tokens (128K), with **Batched sessions** set to 1; choose 32K
to 64K for extra headroom.

## How it works

Jucee is one app made of four parts, all in this repository:

| Folder | What it is | What it does |
| --- | --- | --- |
| [`launcher/`](launcher/) | Menu bar app (Swift) | Starts and stops everything else, shows the console in a native window, shares the cluster key through iCloud, and installs updates. |
| [`supervisor/`](supervisor/) | Background server (C) | Serves the console and the API, keeps the list of models, decides how to split a model across Macs, starts the engines, copies model files between Macs, and checks updates. |
| [`console/`](console/) | Web console (plain HTML, CSS and JavaScript) | The screens you use: Topology, Models, Chat, Benchmark, Metrics, Requests and Logs. No build step and no outside dependencies. |
| [`engine/`](engine/) | Inference engine (C and Metal) | Runs the model on the GPU. Includes the speculative drafters, the Thunderbolt and network code for multi-Mac runs, and the model downloader. It started as DwarfStar. |

On **Launch**, the supervisor weighs each Mac's free memory, link speeds and
model part sizes, then starts the engine on each Mac (copying missing files
from another Mac first). The engine only runs the model
([`docs/PROXY.md`](docs/PROXY.md) explains why). One shared cluster key checks
every control request, engine link and update ([`SECURITY.md`](SECURITY.md),
[`docs/CLUSTER.md`](docs/CLUSTER.md)). Updates are verified (checksum,
Developer ID, notarization), copied between Macs, and rolled back if they fail
to start ([`docs/APP_BUNDLE.md`](docs/APP_BUNDLE.md)). Also here:
[`tests/`](tests/), [`clients/`](clients/) (agent extensions),
[`recipes/`](recipes/) (model builds) and [`bench/`](bench/) (accuracy sets).

## Build from source

You need the Xcode Command Line Tools (`cc`, `make`, `git`, Swift 5.9 or
later) and `python3`. The console tests also need `node`.

```sh
make dmg
```

This builds the engine, the supervisor and the app into `launcher/Jucee.dmg`.
The first build also downloads `omp` and `SwiftTerm` from GitHub. A build from
source is not signed with an Apple Developer ID, so other Macs ask you to allow
it in System Settings → Privacy & Security. It also doesn't join through your
Apple Account and doesn't check GitHub for updates. To use an engine from a
different `ds4` checkout:

```sh
make -C launcher dmg DS4_ENGINE=/path/to/your/ds4
```

## Tests

None of the tests need real model weights. They use fake engines and
downloaders.

```sh
make -C launcher test                       # menu bar app: launch, iCloud trust, updates, first run
make -C supervisor test                     # supervisor: planner, model list, routes, failover, updates
node tests/console_ui_test.js --fixtures    # console UI in jsdom
tests/console_ui_test.sh                    # console UI against a real supervisor
```

Install the console test dependencies first with `cd tests && npm install`. To
test one screen, add `--only topology` (or `--only topology,logs`) after
`--fixtures`.

## Docs

| Doc | What it covers |
| --- | --- |
| [`SUPPORT_MATRIX.md`](SUPPORT_MATRIX.md) | Every supported model, file format, memory size, drafter and run mode |
| [`SECURITY.md`](SECURITY.md) | Cluster keys, API keys, pairing, iCloud sync and update checks |
| [`docs/CLUSTER.md`](docs/CLUSTER.md) | How Macs join a cluster and talk to each other |
| [`docs/NODE_LOSS.md`](docs/NODE_LOSS.md) | What happens when a Mac or a cable drops out |
| [`docs/APP_BUNDLE.md`](docs/APP_BUNDLE.md) | What's inside the app, Thunderbolt setup and how updates install |
| [`docs/CONSOLE.md`](docs/CONSOLE.md) | Console design rules and how the launch planner works |
| [`docs/PROXY.md`](docs/PROXY.md) | Why the supervisor and the engine are separate |
| [`engine/docs/FEATURES.md`](engine/docs/FEATURES.md) | Engine features: Neural Accelerators, speculative decoding, SSD streaming, prompt cache, run modes |
| [`engine/docs/CLIENTS.md`](engine/docs/CLIENTS.md) | Connecting chat apps and coding agents |
| [`supervisor/README.md`](supervisor/README.md) | Supervisor API routes and internals |
| [`launcher/README.md`](launcher/README.md) | Menu bar app, native window and update installer |
| [`console/README.md`](console/README.md) | Running and developing the console |

## Contributing

Pull requests and bug reports are welcome. Start with
[`CONTRIBUTING.md`](CONTRIBUTING.md). For engine and Metal kernel work, also
read [`engine/CONTRIBUTING.md`](engine/CONTRIBUTING.md). Questions and ideas go to
[GitHub Discussions](https://github.com/bitnautlabs/jucee/discussions). To
report a security issue, follow [`SECURITY.md`](SECURITY.md).

## Acknowledgments

Jucee's engine started as DwarfStar (the `ds4` project by Salvatore Sanfilippo
and contributors) and is developed further in this repository (see
[`engine/README.md`](engine/README.md)). DwarfStar builds on `llama.cpp` and GGML for
kernels, quantization formats and the GGUF file format. Other third-party code
is credited in [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).

## License

Jucee is licensed under Apache 2.0 (see [`LICENSE`](LICENSE) and
[`NOTICE`](NOTICE)). The engine in `engine/` keeps its original MIT license
([`engine/LICENSE`](engine/LICENSE)). Third-party components keep their own
licenses.

## Trademarks

Jucee, the Jucee logo and the jelly mascot are trademarks of Bitnaut, LLC. The
Apache License covers the code in this repository. It does not grant any rights
to these marks, and the logo and mascot images are not covered by it. If you
fork or modify Jucee, please use a different name and logo.
