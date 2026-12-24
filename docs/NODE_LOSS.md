# Node Loss & Failover

Peer loss detection and recovery rules (`supervisor/cluster.c`, `supervisor/launch.c`, `engine/ds4_peer_socket.h`, `engine/ds4_tp.c`). Covered end-to-end by `tests/node_loss_e2e.sh` (17 scenarios).

## Core Policy Rules

- **Accident vs deliberate stop:** Failover triggers only on unexpected peer silence, crash, or socket drop — never when an operator stops a machine intentionally (`state: off`), and never while a run is already `stopping`.
- **Keepalive & fast detection:** Engine peer sockets enable TCP keepalive (`5s` idle, `2s` interval, `3` probes, `10s` user timeout in `engine/ds4_peer_socket.h`). Two missed supervisor polls accelerate loss detection when the engine already reports `routing` or `connecting`; healing resets that timer back to `--lost-after`. If a peer's primary address goes silent while a backup interface answers, watches re-home onto the live address before declaring loss.
- **Degradation rules:**
  - **Pipeline / Co-Prefill:** If surviving machines still fit the model cleanly, shrink the run (`3 -> 2 -> 1`, or shed helper to `serving_alone`) and relay in-flight/subsequent requests to the new leader. Never fail over into SSD streaming or on memory-estimate warnings — refuse cleanly if survivors do not fit.
  - **Tensor parallel:** Losing one redundant cable degrades in place (`link` `shape: "cable_lost"`, or TCP fallback when `DS4_TP_TCP_FALLBACK=1`). Losing a rank aborts queued CAS gate waits (750 ms decode / 8.75 s prefill timeout) and either transitions the leader to `serving_alone` (re-prefilling token 0 under `DS4_TP_DECODE_LEADER=1`) or fails the run cleanly when weights are sharded across ranks.
  - **No automatic rejoin:** A peer that comes back online never silently re-grows a shrunk run; the operator explicitly relaunches when ready.

## Physical Cable-Pull Verification

Loopback E2E tests (`tests/node_loss_e2e.sh`) cannot exercise macOS kernel TCP keepalive timeouts over real NICs. After changing socket keepalive, `cable_lost`, or RDMA/TCP failover paths, run one physical Thunderbolt/Ethernet cable-pull drill on a live pair and verify clean `cable_lost` degradation or failover within the 10 s budget.
