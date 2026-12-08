# The Console

UX, product, and presentation rules for the Jucee web console (`console/`). Mechanical CSS, offline-LAN, CSP, and DOM contracts live in `scripts/repo-lint.py`, `tests/console_ui_test.js`, and `tests/supervisor_c_test.sh`.

## Product & Visual Principles

- **Say it once:** Every control and state lives in one place (Launch/Stop once in the header `#model-runs`; host telemetry on Topology, not duplicated on Metrics). Omit sections that have no action or data rather than filling space.
- **No placeholders or derived metrics:** Never show `-`, `0`, or blank rows for unmeasured values. Never derive decode tok/s by dividing completion tokens by total elapsed time — report only engine-measured prefill and decode rates, and never convert sensor units (`W`, `°C`).
- **Plain user language:** Keep internal engine jargon (`hand-back`, `world`, `rank`, `slice`, `coordinator`, `wired limit`, `prefill rows`) out of user-facing console copy and error sentences.
- **Pick the best, do not gate:** Prefer recommending the strongest fitting option and warning on estimates rather than blocking launches unless a hard physical/protocol impossibility exists.
- **Anti-clutter controls:** Unboxed icon buttons, single shared control sizing (`--ctl-h`, `--r-ctl`), chevron folds on `<details>`, no uppercase shouting on tags/banners, no left-border accent stripes outside `.tier-*`, and `rem`-based spacing/typography so the `82.5%` density dial and window zoom scale uniformly.
- **Palettes & themes:** Palette blocks (`[data-palette]`) override color tokens only; node/series colors must remain visually distinct from `--ok`, `--warn`, and `--err`.

## Views & Interaction Rules

- **Navigation:** Keep views ordered by primary workflow (Chat, Topology, Models, Metrics, Requests, Benchmark, Settings, Logs). Remember rail collapse state and preserve scroll, open folds, focus, and text selection across polls.
- **Strategy & launch:** Header strategy is the `Auto` dropdown (`Auto`, `Single`, `Pipeline`, `Tensor`), defaulting to `Single` unless Thunderbolt plus measured benchmark/fit favors multi-Mac. Hover preview shows planned layout without mutating active state; suppress hover previews within 1 s of touch input (`touchLed`).
- **Polling & state freshness:** Poll on a 2 s cadence (500 ms during transitions, 50 ms `?poll=` floor), discard stale out-of-order responses, skip DOM table rebuilds on byte-identical payloads, and bypass `/state` sequence gating for Metrics and Requests.
- **Metrics & Requests:** Clear run metrics on each new launch. Keep Prefill and Spec-prefill lines disjoint; Decode carries no spec-prefill line; Memory plots in context order and samples between requests; charts omit narrative captions. Keep `requestKey` immutable and store failures in a separate ring so burst traffic never evicts error diagnostics.
- **Benchmark:** Runs omit failover so measurements never silently degrade topology. Separate prose and code scores; abort the run on errored requests; compute `Paired shift` per token (flagging shifts within `2*SE` as `no change`) and guard against `promptScheme` mismatches.
- **Chat:** Keep thinking blocks open when no final answer arrived; preserve thinking-scroller `scrollTop` during token deltas and preserve user drafts if a poll briefly sees no model. Markdown and LaTeX render offline via DOM only. Each request sends prior user and assistant turns as text across stops, model switches, and reloads while omitting errored replies, `Stopped.` placeholders, and prior thinking blocks. When Jucee is running a model, app-launched `omp` passes it as the session's initial model (`--model jucee/<modelId>`) while leaving OMP's picker and saved default unchanged. `jucee-bounce.svg` is static artwork animated via GPU-composited CSS in `styles.css` (honoring `prefers-reduced-motion`).

## Settings & Model Library Boundaries

- **Machine vs model settings:** Machine-owned knobs (KV cache folder defaulting to `~/Library/Caches/jucee`, memory/disk cache sizes, idle TTL, default sampling, network/API key) live on Settings; per-model overrides and advanced switches live on Models; exotic engine flags stay in `extra_args`. Empty numeric inputs send no override (using engine/machine defaults shown as placeholders on Settings only — never on Models' non-default fields or toggles).
- **Library hygiene:** Hide companion encoder/drafter files inside their parent model card rather than as standalone launchable entries; do not allow editing attached vision encoders by hand. Keep resident drafters enabled by default while streamed external drafters remain diagnostic (`DS4_STREAMED_DRAFTERS=1`). Conflict dialogs require an explicit choice (never a blind "keep all").
- **Downloads & storage:** Keep the Hugging Face token input blank on display. Downloads `>= 8 GiB` wait for active inference unload unless explicitly overridden (`Download anyway`).

## Desktop Window & Mobile

- **Desktop (`WKWebView`):** No native browser `alert`/`confirm`/`prompt`, no file inputs outside `#chat-image-file`, and respect `beforeunload` dirty checks (`launcher/README.md`). Pressing the sidebar update button from the open app window notifies the launcher so the Console window reopens after the update finishes (or after a refusal or rollback).
- **Phone (`375×812`):** Component-level responsive rules keep every view free of horizontal overflow (`scrollWidth <= innerWidth`), enforce `16px` input font size to prevent iOS Safari auto-zoom, and keep Chat pinned to viewport height.
