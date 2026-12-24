# The Topology Screen & Planner Rules

Topology visualization and multi-Mac placement rules (`console/app.js` + `supervisor/planner.c`). Mechanical placement and graph-byte math live in `supervisor/planner.c`, `tests/*_graph_bytes.json`, `tests/supervisor_c_test.sh`, and `tests/console_ui_test.js`.

## Layout Tiers

- **1–8 Macs:** Draw `.topo-card` machine cards in snake rows with elbow-routed links, `This machine` strip permanence, and compact `TB5` / `N × TB5` link pills. Accent-bar selection indicates focus rather than adding an extra ring.
- **9–16 Macs:** Draw machine rings around an ellipse (`topoLayout`).
- **>16 Macs:** Switch to the list fallback (`TOPO_MAP_MAX`) rather than overlapping unreadable nodes.
- **Detail column:** Show active `Usage` bars and key `Hardware` rows up front, fold secondary `Details`, omit absent sensors rather than showing zeros, show `Draw` or fall back cleanly to `Chip`, and show `Its connections show once it answers.` for offline peers.

## Link Labels & Diagnostics

- A missing required link shows red regardless of chosen strategy.
- Never sum multi-cable bandwidths into a single fake Gb/s headline (label cable count separately, e.g. `3 × TB5`).
- Drop active probe RTT numbers on links currently carrying tensor or pipeline traffic (probe noise misleads during load).
- At 3+ Macs, hide non-selected link labels to prevent clutter, and guarantee label placement does not overlap nodes or other labels (`topoPlaceLabel`).
- Pair Thunderbolt cables by host route (`RTM_GET` `RTF_HOST && RTF_LLINFO`) so slow USB Ethernet adapters never masquerade as Thunderbolt links.

## Runs, Settings Ownership & Placement Decisions

- **Run status & controls:** Keep a single idle-clock owner per run, isolate simultaneous multi-run strips by `runId`, centralize Stop in header `#model-runs`, and disable ring spin under `prefers-reduced-motion`.
- **Setting ownership:** Machine-owned KV caches stay local to each Mac (`sync_key_local`) and KV flags are passed only to the single host or run coordinator (omitted on workers and co-prefill helpers); sampling resolves request > model > machine > engine default; dynamic blends size from their member entries; workers receive an explicit entry snapshot on launch.
- **Placement judgment:**
  - Allow manual exclusion of small Macs in mixed clusters rather than forcing every peer into a split.
  - Ignore link RTT when ordering pipeline routes (bandwidth and memory fit dominate).
  - Distinguish hard facts (refuse launch) from memory/link estimates (warn, do not disable — including on unmeasured links).
  - Keep `tests/*_graph_bytes.json` regenerated whenever engine allocations change (`engine/tests/*_graph_bytes.c`).
