# Clients

## The Jucee Provider for OMP and pi (`clients/jucee-models.ts`)

`clients/jucee-models.ts` registers the `jucee` provider in OMP and pi coding agents, polling Jucee every few seconds so the picker tracks loaded models, blends, and failover across machines without restarting the agent:
- Moves an open session off a stopped model once between turns (preserving `-chat` alias and thinking level) while leaving saved defaults untouched; follows a model without the running mark when the running badge toggles.
- Discovers the serving supervisor locally first, then peers (`JUCEE_BASE_URL` / `JUCEE_ORIGIN` override; `JUCEE_API_KEY` authenticates clustered remote hosts per `docs/CLUSTER.md`).
- Publishes context window, output ceiling, `vision` input capability, and family reasoning levels (`high`/`max` for GLM-5.3 and DeepSeek V4/V4.1; `low`/`medium`/`high` for Qwen3.8; `-chat` disables reasoning).

Install into detected agents with `clients/install.sh` (or `omp` / `pi`), backing up prior copies and logging to `~/.jucee/agent-extension.log`. Verify end-to-end with `node clients/jucee-models.e2e.mjs [extension.ts]`.

## The DeepSeek Harness (`clients/dsh-jucee`)

Cordis plugin installed by `clients/install.sh dsh` (from `~/.jucee/dsh-jucee`) that keeps the `jucee` OpenAI-compatible route synced with the local supervisor (reloading stopped models on next request). In the desktop app, install `~/.jucee/dsh-jucee` via **Plugins** in the sidebar and restart.

## Shared CLI Clients

All clients talk only to the supervisor HTTP API and print full usage when invoked with no arguments:
- `clients/jw.py` — supervisor control, benchmark, profile, kernel-test, and reach CLI (`python3 clients/jw.py` lists all subcommands).
- `clients/nll.py` — per-token logprob and mean NLL via `score_continuation`.
- `clients/jcurl` — `curl` wrapper resolving `~/.jucee/port` (`JUCEE_PORT`) and attaching `JUCEE_API_KEY`.
- `clients/xtable.py` / `clients/gpu_busy.py` — decode `xctrace export` tables and Metal GPU busy intervals.
