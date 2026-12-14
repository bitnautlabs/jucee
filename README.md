<p align="center">
  <img src="launcher/Resources/AppIcon.png" alt="Jucee" width="140">
</p>

<h1 align="center">Jucee</h1>

<p align="center"><b>The easiest way to cluster your Macs for local AI.</b><br>
Add a Mac in a few clicks. Run huge open AI models on one Mac or split across mismatched Macs by each one's memory.</p>

<p align="center">
  <img src="https://img.shields.io/badge/license-Apache%202.0-blue" alt="License: Apache 2.0">
  <img src="https://img.shields.io/badge/platform-Apple%20Silicon-black?logo=apple" alt="Platform: Apple Silicon">
  <img src="https://img.shields.io/badge/macOS-15%2B-lightgrey" alt="macOS 15 or later">
</p>

<p align="center">
  <a href="https://jucee.ai">jucee.ai</a> ·
  <a href="#features">Features</a> ·
  <a href="#install">Install</a> ·
  <a href="#quick-start">Quick start</a> ·
  <a href="#supported-models">Models</a> ·
  <a href="#benchmarks">Benchmarks</a> ·
  <a href="#how-it-works">How it works</a> ·
  <a href="#build-from-source">Build</a> ·
  <a href="#docs">Docs</a>
</p>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/images/console-topology-dark.png">
    <img alt="The console's Topology screen: the Macs on one network, the links between them, and each machine's memory" src="docs/images/console-topology-light.png" width="860">
  </picture>
</p>

Jucee is a free, open-source macOS app that turns your Apple Silicon Macs into
a local AI cluster in a few clicks. Add another Mac over Thunderbolt 5 or your
regular network, and Jucee recommends a model that fits your machines, downloads
it, and splits it across mismatched Macs by each one's memory instead of forcing
rigid 50/50 splits.

- **Cluster mismatched Macs effortlessly:** Combine different Macs (for example
  a 256 GB Mac Studio + 128 GB MacBook Pro) with Asymmetric Tensor & Expert
  Parallelism, Pipeline, or Co-Prefill over Thunderbolt 5 RDMA or LAN, with
  automatic failover if a Mac drops.
- **Run huge open AI models locally:** Runs GLM-5.3 Flash (Z.ai), Qwen3.8 Flash
  Next (Alibaba), Muse Spark Open (Meta), DeepSeek V4.1 Flash (DeepSeek),
  HY4-Flash (Tencent) and Amazon Ergo (Amazon), plus SSD streaming when a model
  exceeds RAM.
- **Drop-in for coding agents and apps:** Chat directly in the Console, use the
  built-in `omp` coding terminal, or connect Claude Code, Codex, and OpenAI or
  Anthropic clients to Jucee's local `/v1/chat/completions`, `/v1/responses`,
  and `/v1/messages` APIs.
- **100% local, zero cloud, zero CLI setup:** Drag Jucee to Applications (or use
  the one-line installer), follow the Setup Wizard, and keep every prompt and
  answer on your own Macs.

You need an Apple Silicon Mac running macOS 15 or later. The smallest setup is
a Mac with 64 GB of memory, which runs the 2-bit Qwen3.8 Flash Next with up to
8,000 tokens of context. That is enough for Chat and short requests. For coding
agents such as Claude Code or Codex, use a Mac with 96 GB or more, or several
Macs together: Claude Code's system prompt and tool definitions alone take
roughly 15,000 to 25,000 tokens. On a 128 GB Mac, Qwen3.8 Flash Next (Fresh)
runs its full 262,144-token context. More memory, or more Macs, fits bigger
models and longer prompts.

You also need free space on your SSD for the model you download: 137 GiB for
the smallest tier of Qwen3.8 Flash Next, up to 583 GiB for the largest tier of
Amazon Ergo. Models that download in parts need up to 155 GiB more while the
parts are joined. **Downloads** shows each size and tells you when a Mac does
not have enough free space. The download is the slow step: 137 GiB takes about
20 minutes on a 1 Gb/s connection and over 3 hours on 100 Mb/s.

## Features

### Easy to set up

Jucee is one app you drag to Applications. There is nothing else to install,
and you never need the command line (except for a one-time RDMA switch on
macOS 26; see [Using Thunderbolt 5](#using-thunderbolt-5-between-macs)). If you
prefer Terminal, [Install](#install) also has a one-line installer.

- **A Setup Wizard walks you through it.** It opens the first time you start
  Jucee, recommends a model that fits your Macs, and helps you add your other
  Macs.
- **Adding a Mac takes a few clicks.** Jucee needs to get onto the other Mac
  first:
  - **SSH:** turn on Remote Login on that Mac and make sure someone is logged
    in there. The wizard copies, installs and starts Jucee for you; you type
    that Mac's administrator password once. Then click **Allow** when macOS
    asks for Local Network access on that Mac.
  - **AirDrop:** send it from the Setup Wizard, open it once on the other Mac,
    and click **Allow** for Local Network access.
  - **Manual:** download it from jucee.ai on that Mac, open it, and click
    **Allow** for Local Network access.

  Once Jucee is running on both Macs, they find each other on your local
  network. A shared cluster key makes sure only your Macs can control each
  other. How a Mac gets it depends on how you added it:
  - **Added over SSH:** the wizard gives it the key.
  - **Same Apple Account:** Macs signed in to the same Apple Account make and
    share a key through iCloud on their own, with no code.
  - **Anything else:** click **Secure** in Add machines. If that Mac has no
    Remote Login, check that both screens show the same 6-digit code, then
    click **Add**.

  A Mac with no key trusts your local network (see the warning under
  [Install](#install)).
- **One-click model downloads.** **Models → Downloads** shows which models
  fit on your Macs. One click downloads the model with its drafter and vision
  encoder. You can also use a model file you already have.
- **Launch figures out the rest.** **Auto** picks the run mode and how to split
  the model across your Macs. If it doesn't fit, Jucee tells you why and offers
  SSD streaming if the model supports it.
- **Updates itself on every Mac.** Jucee offers signed, notarized updates from
  GitHub Releases, Macs in a cluster copy a newer version from each other, and
  a failed update rolls back on its own (see [How it works](#how-it-works)).

### Run one model across several Macs

- **Four run modes.** Single, Pipeline, Tensor and Co-Prefill. Jucee picks the
  best one for your Macs, or you can choose. See [Run modes](#run-modes).
- **Works with Macs of different sizes.** See
  [Asymmetric Tensor & Expert Parallelism](#asymmetric-tensor--expert-parallelism)
  below.
- **A different model on each Mac.** Run several models at the same time across
  your cluster, each on its own Macs.
- **Download once (or split across Macs).** Download a model on one Mac, or let
  Jucee split a download across your Macs when no single Mac has enough free
  disk for the whole file. When you launch across several Macs, each Mac that
  helps receives only its share of the model over your network and keeps it for
  next time; **Models → Model parts kept here** lists these parts and can delete
  them. Pipeline SSD streaming also uses only each Mac's share (Single and
  Tensor SSD streaming still need the whole file). Each Mac also gets the
  drafter and vision encoder it needs, and no file is sent twice. For example,
  with Amazon Ergo's Squeezed tier on a 256 GB Mac Studio and a 128 GB MacBook
  Pro, the MacBook receives about 109 GiB, not the whole 327 GiB file.
- **One-click Blends.** Save a model, the Macs it runs on, the run mode and your
  settings as a **Blend**, and relaunch the same setup in one click.

### Asymmetric Tensor & Expert Parallelism

Tensor mode splits each layer across your Macs, sized to each Mac's memory
and speed. This is how Jucee runs one model on Macs that are not the same size,
including a model too big for either Mac alone.

The models Jucee runs are "mixture of experts" models. Each layer has many small
expert networks, and only a few of them are used for each token. In Tensor mode,
each Mac holds a share of every layer's experts (and, for some models, of the
rest of the layer's work). While reading a prompt, the Macs work on every layer
together and combine their results. When the leading Mac can hold every expert,
it writes the answer on its own, so no step waits on the cable.

Your Macs are rarely the same. One might have 256 GB of memory and the other
128 GB, and one might be faster than the other. An even split would give the
smaller Mac more than it can hold, and the faster Mac would sit waiting for the
slower one. So Jucee sizes each Mac's share:

- **It caps each Mac's share at what its memory can hold**, so the smaller Mac
  never runs out of memory.
- **It balances the work by each Mac's measured speed**, so the faster Mac does
  more and neither one sits waiting for the other. A Mac's first run gets an
  even share (as far as its memory allows), and that run is its measurement.

The result: on November 29, 2026, a 256 GB Mac Studio and a 128 GB MacBook Pro
ran DeepSeek V4.1 Flash `MXFP4` (278 GiB in memory, more than either Mac holds)
together at 64.8 tokens per second with a 16K prompt. On the same two Macs,
exo's even split of GLM-5.3 Flash ran out of memory on the MacBook Pro (see
[Benchmarks](#benchmarks)). Sized shares are the default for Tensor mode, and
work best over Thunderbolt 5 RDMA. Details are in
[`ds4/docs/FEATURES.md`](ds4/docs/FEATURES.md) and
[`ds4/docs/DISTRIBUTED.md`](ds4/docs/DISTRIBUTED.md).

### Co-Prefill: a second Mac reads long prompts faster

Before a model can answer, it has to read your whole prompt. With a big
document or a large codebase, that reading is most of the wait. Co-Prefill puts
a second Mac to work on it.

- **The main Mac runs the model and writes every answer.** The helper Mac loads
  only the first part of the model's layers and runs them on each part of the
  prompt. The main Mac runs the rest of the layers.
- **The helper can be a much smaller Mac.** It only needs memory for its layers,
  not the whole model, so a Mac too small to run the model can still speed it
  up.
- **The answer is exactly the same.** A helped prompt gives the same result, bit
  for bit, as the main Mac alone.
- **Jucee balances it for you.** It measures both Macs and gives the helper
  just enough layers that both finish each part of the prompt at the same time.
  **Auto** picks Co-Prefill when a benchmark showed it is faster on your Macs.
- **Nothing breaks if the helper leaves.** If the helper Mac drops out, the main
  Mac carries on alone without stopping your request.

It works with all six model families. On November 29, 2026, with a 128 GB
MacBook Pro helping a 256 GB Mac Studio, HY4-Flash read a 32K prompt 24% faster
than on the Studio alone. See [`ds4/docs/FEATURES.md`](ds4/docs/FEATURES.md) for details.

### Thunderbolt 5 RDMA, with as many cables as you have

With Thunderbolt 5 on both Macs and macOS 26.2 or later, Jucee connects them
with RDMA: one Mac sends data straight into the other's memory, which is much
faster than a normal network.

- **More cables, more bandwidth.** Plug in several Thunderbolt 5 cables between
  the same two Macs. Jucee sets up each port and spreads large transfers across
  all of the cables.
- **Sets itself up.** Jucee configures the ports and turns off Thunderbolt
  Bridge for you. The only manual step is turning on RDMA once on each Mac (see
  [Using Thunderbolt 5](#using-thunderbolt-5-between-macs)).
- **Without Thunderbolt.** Macs without a cable between them use your
  regular network.

### Self-healing when a Mac or a cable fails

When a model runs across several Macs, Jucee plans for losing any one of them.
Most launches come with a backup plan for each Mac: how to run the same model
on the Macs that would be left. If something fails, Jucee switches to that plan on
its own.

- **A Mac crashes, loses power, goes to sleep or leaves the network.** Jucee
  notices within about 20 seconds (sooner if the link has already broken) and
  relaunches the model on the remaining Macs. The console tells you what
  happened, for example: *The model moved off Mac Studio. Running on MacBook Pro.*
- **Any Mac can fail, including the one in charge.** If the leading Mac goes
  down, the others take over by themselves.
- **It keeps going after more than one loss.** After a failover, Jucee makes a
  new backup plan for the Macs that are left. Four Macs can fall back to three,
  then two, then one, as long as the model still fits.
- **A cable comes out.** If you unplug one of several Thunderbolt cables, Jucee
  moves the traffic onto the cables that are left without reloading the model.
  If you pull the only cable but the Macs can still reach each other over Wi-Fi
  or Ethernet, a Pipeline run keeps going over that slower link. A Tensor run
  moves to one Mac if the model fits there, and otherwise carries on over the
  slower link.
- **The Co-Prefill helper leaves.** The main Mac drops the helper and carries
  on alone, with no reload. If the main Mac goes and the model fits on the
  helper, the helper takes over.
- **Your requests.** The answer being written at the moment of the failure
  usually can't be finished. It ends with a message naming the Mac that stopped,
  and you can send it again. (If another Mac fails while the leading Mac was
  writing the answer on its own, the leading Mac finishes it.) Requests that arrive during the switch wait and are
  answered as soon as the model is back.
- **When the Mac comes back.** It waits idle so it doesn't interrupt the
  running model. Your original setup is one click away.
- **Someone stops the model on purpose.** If someone stops the model on one
  of the Macs, or launches something else there, Jucee ends the run instead of
  fighting them.

Every case is described in [`docs/NODE_LOSS.md`](docs/NODE_LOSS.md).

### Run models bigger than your Mac's memory

- **SSD streaming.** When a model doesn't fit in memory, Jucee keeps the parts
  it needs most in memory and reads the rest from the SSD as it goes. This is
  how the 816B Muse Spark Open runs on a single 128 GB Mac.
- **Lookup tables stay on the SSD.** DeepSeek V4.1 Flash, HY4-Flash, Qwen3.8
  Flash Next and Amazon Ergo keep large lookup or token-embedding tables on disk,
  so only the weights that do the work take up memory.

### Fast

- **Neural Accelerators.** On M5 Macs, Jucee reads prompts using the GPU's
  Neural Accelerators.
- **Speculative decoding.** A small "drafter" model guesses the next few words
  and the big model checks them all at once. The output is exactly the same,
  just faster. Every model comes with a drafter (DFly2, DFlash 2, DSpark, or MTP
  built into the model).
- **It remembers what it has read.** Each conversation's state stays in memory
  while its session is open, so a follow-up message doesn't make it read the
  whole conversation again. Images are remembered too. Set a **Cache folder** in
  Engine settings to also keep conversations on disk, so they resume even after
  a restart.
- **Several conversations at once.** One model can answer several requests at
  the same time: 2 by default. A request beyond that waits until one finishes.
  To raise it, set **Batched sessions** in **Engine settings**; Jucee keeps it
  to what fits in memory. Coding agents that run subagents in parallel benefit
  from a higher number.
- **Built-in benchmarks.** Measure speed (generation, prompt reading and time
  to first token) and accuracy (MMLU, ARC-Challenge, HellaSwag, TruthfulQA,
  Winogrande and GSM8K) from the console, with live GPU
  clock and temperature so you can see if a Mac is slowing down from heat.

See [Benchmarks](#benchmarks) for the numbers.

### Works with your apps and coding agents

- **OpenAI and Anthropic APIs.** Jucee supports `/v1/chat/completions`,
  `/v1/responses`, `/v1/messages` and `/v1/models`, so most chat apps and coding
  agents can use it once you point them at Jucee's address.
- **Images.** Send PNG or JPEG images to models that support vision.
- **Safe tool calls.** Jucee keeps tool calls and reasoning separate from the
  answer, never mistakes a code example for a tool call, and stops a model that
  starts repeating itself.
- **A built-in coding agent.** The desktop app includes the
  [omp](https://github.com/can1357/oh-my-pi) coding agent: click **Open project
  in omp** in the Chat tab. Extensions for omp and pi are in
  [`clients/`](clients/).

### Private

- **Your data stays on your Macs.** The models run on your hardware, and your
  prompts and answers never leave it.
- **No tracking.** Jucee has no analytics or crash reporting, and nothing it
  sends names you or your Macs.
- **It only goes online to:** download models from Hugging Face, check GitHub
  for new versions, and, on a Mac signed in to iCloud, keep your encrypted
  cluster key in your private iCloud database. When a benchmark of a model
  from Jucee's catalog finishes, a released Jucee sends the result to Community
  Benchmarks: each Mac's product, chip and memory, the model and the measured
  numbers, without machine names, addresses, file names or prompts, plus a
  random id this Mac made for Community Benchmarks so the board counts each Mac
  once and compares the same Macs across releases. That upload is on by
  default; turn off Upload finished benchmarks in Engine settings to stop it.
  A Jucee you build yourself never sends one by itself, and any Jucee sends one
  when you press Share, after showing you exactly what goes. Macs in a cluster talk to
  each other over your local network.

## Install

1. Download the latest release from [jucee.ai](https://jucee.ai) or
   [GitHub Releases](https://github.com/bitnautlabs/jucee/releases/latest).
2. Open the DMG and drag **Jucee** to your Applications folder.
3. Open Jucee. Its icon appears in the menu bar and the Setup Wizard opens.

Or install from Terminal in one step, instead of steps 1 and 2:

```sh
curl -fsSL https://jucee.ai/install.sh | sh
```

To use more Macs, install Jucee on them the same way, or let the Setup Wizard
install it for you (see step 1 below).

> [!WARNING]
> Out of the box, a Mac that isn't in a cluster lets anyone on your network use
> its console and API with no password. On a network you don't fully trust (a
> café, a shared office), set an API key in **Engine settings**, or add your Macs
> to a cluster. Traffic is plain HTTP, not encrypted. See
> [`SECURITY.md`](SECURITY.md).

## Quick start

1. **Add your other Macs (optional).** Macs on the same Apple Account join on
   their own. For any other Mac, click **Add machines** on the Topology screen,
   or choose **Setup Wizard…** from the menu bar, and pick SSH, AirDrop or a
   6-digit code (see [Easy to set up](#easy-to-set-up) and
   [`docs/CLUSTER.md`](docs/CLUSTER.md)).
2. **Get a model.** Pick one in the Setup Wizard, or open **Models →
   Downloads**. Jucee shows which models fit on your Macs and downloads the
   right files for you. If you already downloaded a supported model file (GGUF
   format), use **Add model** instead.
3. **Launch it.** Pick a model and click **Launch**. Jucee picks the best run
   mode for your Macs (**Auto**), or you can choose one yourself. If a model
   doesn't fit in memory, the launch plan offers **SSD streaming** (all models
   except Qwen3.8 Flash Next). Each model
   also has a Settings panel for context length, drafter, and more.
4. **Use it.** Chat in the **Chat** tab, or point any OpenAI-compatible app at:

   ```
   http://localhost:47291/v1        # on the same Mac
   http://jucee.local:47291/v1      # from another device on your network
   ```

   Anthropic clients such as Claude Code use the address without `/v1` (for
   example `http://localhost:47291`). To start Claude Code on the model you
   launched, point every model role at it:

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

   Replace `qwen38-q4k` with your model's id. For a model from **Downloads**,
   the id is its download name, listed in [`SUPPORT_MATRIX.md`](SUPPORT_MATRIX.md)
   (for example `glm53-q2` or `hy4-flash-q4km`); the names that
   `curl -s http://localhost:47291/v1/models` lists work too. A request that
   names a different model is refused or loads that model instead, so every
   role has to name the one you run. For Codex, add a `jucee` provider to
   `~/.codex/config.toml` and run `codex --model qwen38-q4k -c
   model_provider=jucee` with your model's id. Once your Macs form a cluster,
   other devices need the cluster's API key. You can copy it from **Engine
   settings**. Full setup for Claude Code, Codex, Pi and OpenCode is in
   [`ds4/docs/CLIENTS.md`](ds4/docs/CLIENTS.md).
5. **Save it as a Blend (optional).** Click **Save as blend** on the Topology
   screen. Your Blends appear under
   **Models → Blends**.

To get back to the console later, click the Jucee icon in the menu bar and
choose **Open Console** (or **Open in Browser**). Other devices can open
`http://jucee.local:47291`.

### The console

The console opens in the app's own window or in any browser on your network.

- **Topology:** your Macs, the links between them, and each Mac's memory.
- **Models:** what you have installed, **Downloads** (which shows what fits on
  your Macs), and your saved **Blends**.
- **Chat:** talk to the model, attach images, or open a project in omp.
- **Benchmark:** speed and accuracy tests, with live GPU clock and temperature.
- **Metrics, Requests and Logs:** see what the model is doing right now.

### Using Thunderbolt 5 between Macs

Thunderbolt 5 lets one Mac send data straight into another Mac's memory (this
is called RDMA), which is much faster than a normal network. Both Macs need
Thunderbolt 5 and macOS 26.2 or later.

1. Turn on RDMA once on each Mac:
   - **macOS 27:** System Settings → Privacy & Security → Developer Tools →
     RDMA over Thunderbolt.
   - **macOS 26:** Start up in Recovery, open Terminal, run `rdma_ctl enable`,
     then restart. See Apple's
     [TN3205](https://developer.apple.com/documentation/technotes/tn3205-low-latency-communication-with-rdma-over-thunderbolt).
2. Plug in one or more Thunderbolt 5 cables between the Macs.

Jucee does the rest. macOS asks for your password once while Jucee sets up the
ports. Details are in [`docs/APP_BUNDLE.md`](docs/APP_BUNDLE.md).

To check that a run uses RDMA, open **Topology**: the link between the Macs is
labeled RDMA. If it says TCP, the run is not using RDMA.

## Run modes

| Mode | What it does | When to use it |
| --- | --- | --- |
| **Single** | The whole model runs on one Mac. | The model fits on one Mac, or fits with SSD streaming. |
| **Pipeline** | Each Mac holds some of the model's layers, and the work passes from one Mac to the next. | The model is too big for one Mac. Works well over a normal network. |
| **Tensor** | Every layer is split across the Macs, and they read each prompt together. Jucee uses [Asymmetric Tensor & Expert Parallelism](#asymmetric-tensor--expert-parallelism): each Mac gets a share sized to its memory and speed, so a smaller Mac is not overloaded. | You want the most speed from two or more Macs, ideally over Thunderbolt 5. |
| **Co-Prefill** | One Mac runs the model, and a second Mac helps read long prompts faster. The main Mac must hold the whole model; the helper can be smaller. The answer is exactly the same as running on one Mac. | You send long prompts (big documents, large codebases) and have a second Mac. |

## Supported models

All six model families download inside Jucee from
[huggingface.co/jucee](https://huggingface.co/jucee), together with the vision
encoder and drafter that go with each one. Every model supports all four run
modes; which ones you can use depends on your Macs.

"Tiers" are the size options for each model. A smaller tier needs less memory
but is a little less accurate. "RAM" is how much memory the model uses once
loaded. "dl" is the download size. "Active" is the part of the model used for
each token, which is what sets the speed. The "Drafter" is the small helper
model used for speculative decoding; "built-in MTP" means the model has one
built in, so there is nothing extra to download.

| Model | Parameters | Tiers and size | Recommended memory | Drafter | Vision |
| --- | --- | --- | --- | --- | --- |
| **DeepSeek V4.1 Flash** | 755B (16.8B active) | **Pure** (`MXFP4`, 278 GiB RAM · 467 GiB dl)<br>**Squeezed** (`Q2`, 152 GiB RAM · 341 GiB dl) | 384 GB+ across Macs (for example a 256 GB + 128 GB pair), or a 512 GB Mac<br>256 GB, or 128 GB + SSD streaming | DFly2 (7.5 GiB) | Yes (0.9 GiB) |
| **GLM-5.3 Flash** | 313B (17.4B active) | **Fresh** (`Q4_K` + `Q8_0` attention, 173 GiB RAM · 173.2 GiB dl)<br>**Squeezed** (`Q2`, 90 GiB RAM · 90 GiB dl) | 256 GB, or 128 GB + SSD streaming<br>128 GB | DFly2 (5.5 GiB) + built-in MTP | Yes (1.1 GiB) |
| **HY4-Flash** | 219B (11.6B active) | **Pure** (`Q8_0`, 154 GiB RAM · 213.1 GiB dl)<br>**Fresh** (`Q4_K_M`, 98 GiB RAM · 157 GiB dl) | 256 GB, or two 128 GB Macs<br>128 GB | DFly2 (0.8 GiB) | Yes (1.0 GiB) |
| **Qwen3.8 Flash Next** | 177B (7.3B active) | **Fresh** (`Q4`, 70 GiB RAM · 165.1 GiB dl)<br>**Squeezed** (`Q2`, 42 GiB RAM · 137.1 GiB dl) | 128 GB<br>64 GB (8K context) | Built-in MTP | Yes (0.6 GiB) |
| **Muse Spark Open** | 816B (42B active) | **Fresh** (`MXFP4`, 429 GiB RAM · 429.3 GiB dl)<br>**Squeezed** (`UD-IQ2_XXS`, 210 GiB RAM · 210 GiB dl) | 512 GB, or 128 GB+ with SSD streaming<br>256 GB, or 128 GB + SSD streaming | DFlash 2 (4.4 GiB) | Yes (2.0 GiB) |
| **Amazon Ergo** | 1.1T (55B active) | **Pure** (`MXFP4`, 575 GiB RAM · 583 GiB dl)<br>**Fresh** (`IQ2_XXS / MXFP4`, 421 GiB RAM · 429 GiB dl)<br>**Squeezed** (`Q2`, 319 GiB RAM · 327 GiB dl) | 768 GB+ across Macs, or 128 GB+ with SSD streaming<br>512 GB, 512 GB+ across Macs (for example two 256 GB Macs, Tensor), or 128 GB+ with SSD streaming<br>512 GB, 384 GB+ across Macs (for example 256 GB + 128 GB, Tensor), or 64 GB+ with SSD streaming | DSpark (3.3 GiB) | No |

DeepSeek V4.1 Flash, HY4-Flash, Qwen3.8 Flash Next and Amazon Ergo download more
than they load into memory because their lookup or token-embedding tables stay
on the SSD. For exact file formats and sizes, see [`SUPPORT_MATRIX.md`](SUPPORT_MATRIX.md).

Free disk needed is the "dl" size, plus the extra space for joining a split
download: 95 GiB for DeepSeek V4.1 Flash Pure, 155 GiB for HY4-Flash Pure,
98 GiB for HY4-Flash Fresh, 45 GiB for Muse Spark Open Fresh, 47 GiB for Muse
Spark Open Squeezed, 45 GiB for Amazon Ergo Fresh, 43 GiB for Amazon Ergo
Squeezed and 43 GiB for Amazon Ergo Pure.

A 256 GB Mac Studio and a 128 GB MacBook Pro together hold Amazon Ergo's
Squeezed tier (319 GiB) in Tensor mode. The longest context measured on this
pair is 131,072 tokens (128K), with **Batched sessions** set to 1, and it
leaves room for the KV cache. Choose 32K to 64K for extra headroom.

<details>
<summary>More screenshots: Chat with the built-in omp coding agent</summary>
<p align="center">
  <img alt="The console's Chat screen with the omp coding agent" src="docs/images/console-chat-dark.png" width="860">
</p>
</details>

## Benchmarks

These numbers were measured for the v0.1.0 release on November 29, 2026 (the
GLM-5.3 Flash Pipeline row on November 27), on a **Mac Studio (M5 Ultra,
256 GB)** and a **MacBook Pro (M5 Max, 128 GB)**. We compared Jucee
v0.1.0 with exo 0.3.70 (another app for running models across Macs) and with
DwarfStar (`main` at `b3f50180`), the project Jucee's engine grew out of.

- **Generation** is how fast the model writes its answer.
- **Prompt** is how fast it reads your input before it starts answering.
- Both are in tokens per second (a token is roughly three quarters of a word).
- Each run started with no cached prompt and wrote 128 tokens (in the GLM-5.3
  Flash pipeline row, Jucee wrote 256 and exo 128), with the default drafters
  on. Two-Mac runs used
  Thunderbolt 5 RDMA.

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

- **Muse Spark Open** (816B, `UD-IQ2_XXS`, DFlash 2 drafter) ran on a single
  256 GB Mac Studio. With a 32K prompt it read 807 tokens/s and generated
  35.7 tokens/s. exo needs more than one Mac Studio for this model.
- **DeepSeek V4.1 Flash** (`MXFP4`, 278.3 GiB in memory) ran across the Studio
  and the MacBook Pro over Thunderbolt 5. With a 16K prompt it read 2,209
  tokens/s and generated 64.8 tokens/s.
- **Amazon Ergo** (1.1T, `Q2`, DSpark drafter) ran across the same 256 GB Mac
  Studio and 128 GB MacBook Pro over Thunderbolt 5 RDMA on December 5, 2026.
  With an 8K prompt it read 743 tokens/s (prose) and 657 tokens/s (code), and on
  a 14K prompt it generated 34 to 36 tokens/s on follow-up turns.

## How it works

Jucee is one app made of four parts, all in this repository:

| Folder | What it is | What it does |
| --- | --- | --- |
| [`launcher/`](launcher/) | Menu bar app (Swift) | Starts and stops everything else, shows the console in a native window, shares the cluster key through iCloud, and installs updates. |
| [`supervisor/`](supervisor/) | Background server (C) | Serves the console and the API, keeps the list of models, decides how to split a model across Macs, starts the engines, copies model files between Macs, and checks updates. |
| [`console/`](console/) | Web console (plain HTML, CSS and JavaScript) | The screens you use: Topology, Models, Chat, Benchmark, Metrics, Requests and Logs. No build step and no outside dependencies. |
| [`ds4/`](ds4/) | Inference engine (C and Metal) | Runs the model on the GPU. Includes the speculative drafters, the Thunderbolt and network code for multi-Mac runs, and the model downloader. It started as DwarfStar. |

Other folders: [`tests/`](tests/) has the test suites, [`clients/`](clients/)
has the coding agent extensions and helper scripts, [`recipes/`](recipes/) has
the scripts that build each model file, and [`bench/`](bench/) has the question
sets for the built-in accuracy tests.

**The supervisor and the engine are separate on purpose.** The engine only runs
the model. Everything else (the console, the model list, finding other Macs,
metrics) lives in the supervisor. [`docs/PROXY.md`](docs/PROXY.md) explains why.

**What happens when you click Launch.** The supervisor looks at how much memory
each Mac has free, how fast the links between them are, and how big each part
of the model is. From that it works out where each piece of the model goes. It
then starts the engine on each Mac. If a Mac is missing a file, it gets a copy
from another Mac first.

**Security.** Macs in a cluster share one secret key. Every control request,
every link between engines, and every update between Macs is checked against
that key, so a machine outside the cluster cannot control your Macs or send
them code. A Mac that is not in a cluster trusts its local network (see the
warning under [Install](#install)). Full details are in
[`SECURITY.md`](SECURITY.md) and [`docs/CLUSTER.md`](docs/CLUSTER.md).

**Updates.** Jucee checks GitHub Releases for new versions and verifies each
download's checksum, Apple Developer ID signature, and notarization before
offering it. When one Mac in a cluster updates, the others copy the new version
from it. The new version waits until nothing is running, then a small helper
swaps it in, keeps a backup, and puts the old version back if the new one does
not start. See [`docs/APP_BUNDLE.md`](docs/APP_BUNDLE.md).

## Build from source

You need the Xcode Command Line Tools (`cc`, `make`, `git`, Swift 5.9 or
later) and `python3`. The console tests also need `node`.

```sh
make dmg
```

This builds the engine, the supervisor and the app, and packages them into
`launcher/Jucee.dmg`. The first build also downloads `omp` and `SwiftTerm` from
GitHub.

By default, a build from source is not signed with an Apple Developer ID, so
other Macs ask you to allow it in System Settings → Privacy & Security. It also
doesn't join through your Apple Account and doesn't check GitHub for updates.

To build the app with an engine from a different `ds4` checkout:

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

Before running the console tests, install their dependencies with
`cd tests && npm install`. To test one screen, add `--only topology` (or a
list like `--only topology,logs`) after `--fixtures`.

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
| [`ds4/docs/FEATURES.md`](ds4/docs/FEATURES.md) | Engine features: Neural Accelerators, speculative decoding, SSD streaming, prompt cache, run modes |
| [`ds4/docs/CLIENTS.md`](ds4/docs/CLIENTS.md) | Connecting chat apps and coding agents |
| [`supervisor/README.md`](supervisor/README.md) | Supervisor API routes and internals |
| [`launcher/README.md`](launcher/README.md) | Menu bar app, native window and update installer |
| [`console/README.md`](console/README.md) | Running and developing the console |

## Contributing

Pull requests and bug reports are welcome. Start with
[`CONTRIBUTING.md`](CONTRIBUTING.md). For engine and Metal kernel work, also
read [`ds4/CONTRIBUTING.md`](ds4/CONTRIBUTING.md). To report a security issue,
follow [`SECURITY.md`](SECURITY.md).

## Acknowledgments

Jucee's engine started as DwarfStar (the `ds4` project by Salvatore Sanfilippo
and contributors) and is developed further in this repository (see
[`ds4/README.md`](ds4/README.md)). DwarfStar builds on `llama.cpp` and GGML for
kernels, quantization formats and the GGUF file format. Other third-party code
is credited in [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).

## License

Jucee is licensed under Apache 2.0 (see [`LICENSE`](LICENSE) and
[`NOTICE`](NOTICE)). The engine in `ds4/` keeps its original MIT license
([`ds4/LICENSE`](ds4/LICENSE)). Third-party components keep their own
licenses.

## Trademarks

Jucee, the Jucee logo and the jelly mascot are trademarks of Bitnaut, LLC. The
Apache License covers the code in this repository. It does not grant any rights
to these marks, and the logo and mascot images are not covered by it. If you
fork or modify Jucee, please use a different name and logo.
