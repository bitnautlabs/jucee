# Clients

## The Jucee provider for OMP and pi

`jucee-models.ts` is an extension for the OMP and
pi coding agents. It makes whatever Jucee is serving appear in the agent's model
picker as the `jucee` provider, and keeps it current while the agent is open:

- **It follows Jucee.** The list is read every few seconds. Load another model,
  stop the run or move it to another machine, and the picker changes with no
  restart. A read that fails keeps the list it had: a blip is not a stopped
  run.
- **It moves a session off a model that is gone**, to the same kind of alias
  (`-chat` to `-chat`, otherwise the base id), once, between turns, keeping
  the thinking level. The saved default role is not touched, and it moves only
  the session the agent was opened with.
- **It finds the machine that is serving**: this machine's supervisor first,
  then the peer that is. `JUCEE_BASE_URL` overrides it; `JUCEE_ORIGIN` points the
  search at a supervisor on another address or port. A machine in a cluster
  asks a client on another machine for the cluster's API key: `JUCEE_API_KEY`,
  copied from Engine settings' `API key` row (`docs/CLUSTER.md`).
- **It lists each model as the console names it**: OMP's picker shows a model's
  id and nothing else, so the supervisor's ids are the console's names, with
  `(blend)` and `(running)`; a session follows its model when the running mark
  changes rather than moving.
- **It says whether the run takes an image**, from the engine's own `vision`
  on its `/v1/models` row, or the registry's running entry for a build that
  does not answer it yet.
- **It says which reasoning levels each model has**, as the engine reads them:
  GLM-5.3 and DeepSeek V4/V4.1 have `high` and `max`; Qwen3.8 has `low`,
  `medium` and `high`. pi uses these: `xhigh` on GLM is sent as `max`. OMP keeps
  its own list and sends `xhigh` as `high`, which the engine reads as High for
  every family, so in OMP choose `max` for GLM's deepest reasoning.
  `-chat` is the alias with no reasoning.

OMP's built-in vLLM discovery defaults to the same port and finds the same
ids, but calls them "vllm", drops the context window and pairs the engine's
aliases under one display name. This provider is the same endpoint with
Jucee's own metadata: the context window and output ceiling the model entry
advertises, and image input.

Install it into every agent found here:

```sh
clients/install.sh
```

or one of them: `clients/install.sh omp`, `clients/install.sh pi`. Each agent
loads TypeScript extensions from its own folder, so the one file serves both,
and an agent that is not installed is skipped. A copy that
is already there is kept beside the new one with the date on it, and pi's older
`jucee.ts`, which registers the same provider, is set aside the same way.
Restart the agent afterwards. The extension logs to `~/.jucee/agent-extension.log`.

`clients/jucee-models.e2e.mjs` is the arbiter for it: it runs omp headless
against a fake Jucee and asks the agent what its picker lists, through every
switch this page describes, including image input appearing and going away on
the same ids. `node clients/jucee-models.e2e.mjs [extension.ts]`
(default: the installed one) writes `jucee-models.e2e-result.json` beside
itself.

## The DeepSeek Harness: `dsh-jucee`

For the DeepSeek Harness, `dsh-jucee` is a Cordis plugin package installed by
`clients/install.sh dsh` into every profile (`dsh plugin --profile <name> add`,
from a copy at `~/.jucee/dsh-jucee`):

- **`dsh-jucee`: the `jucee` route follows Jucee.** The harness routes
  OpenAI-compatible servers through its pi-ai adapter (`llm-pi-ai` settings).
  The plugin reads what Jucee serves every few seconds and updates the `jucee`
  route's models through the settings service so the adapter re-registers the
  route live. The route's endpoint is this machine's supervisor, which relays
  to whichever machine serves the model; a run that stopped keeps its list and
  the next request loads it back. Each model carries its family's reasoning
  levels (`high`/`max` for GLM-5.3 and DeepSeek, `low`/`medium`/`high` for
  Qwen3.8; `-chat` and `-no-think` disable reasoning) and `image` input when
  the engine reports `vision: true`.

The desktop app keeps its own profile (`dsh` refuses to change it from CLI):
open **Plugins** in the app's sidebar, install `~/.jucee/dsh-jucee`, and
restart the app. `install.sh` stamps the commit hash into `package.json`'s
`version` and `~/.jucee/agent-extension.log` logs `dsh: loaded` on startup.
`JUCEE_ORIGIN` points it at a supervisor other than this machine's.

## Shared CLI clients

Small clients of the app's HTTP API that talk to the supervisor (never starting
an engine directly). Each prints its usage when called with no arguments:

- `xtable.py EXPORT.xml ...`: decodes an `xctrace export` table (columns, first
  rows, summed columns, or `--timeline BUCKET_MS` for GPU busy over time).
- `gpu_busy.py EXPORT.xml`: reports GPU busy intervals from a
  `metal-gpu-intervals` export.
- `jw.py SUBCOMMAND ...`: Python CLI and importable module wrapping the
  supervisor API (`settings`, `register`, `launch-alone`, `launch-pair`,
  `launch-pipe`, `launch-stages`, `stop`, `stop-host`, `rate`, `score`, `logs`,
  `log-mark`, `log-since`, `prompt`, `conc`, `host`, `machines`, `bench-body`,
  `arms`, `bench-cancel`, `wait-build`, `profile`, `profile-export`).
- `nll.py HOST MODEL_ID FIXTURE OUT.json`: computes per-token log-probabilities
  and mean NLL via the supervisor API (`score_continuation`).
- `jcurl CURL-ARGS...`: `curl` wrapper that resolves the supervisor port from
  `JUCEE_PORT` / `~/.jucee/port` and attaches `JUCEE_API_KEY` as a bearer token.
