# Inference Across Machines

Distributed execution architecture for `engine/` (`engine/ds4_tp.c`, `engine/ds4_distributed.c`, `engine/ds4_coprefill.c`). Failover rules live in [`../../docs/NODE_LOSS.md`](../../docs/NODE_LOSS.md); planner rules live in [`../../docs/TOPOLOGY.md`](../../docs/TOPOLOGY.md).

## Modes (`N >= 2`)

Every distributed path, split, verify window, and transport must work for `N = 2` up to the engine's maximum (never hardcode two machines). Test every distributed change at both `N = 2` and `N = 3` (including pipeline vision).
- **Tensor parallel (`--tp`):** Shards weights across ranks with lockstep command dispatch and RDMA/TCP collective gates. A pair slower than a single Mac is a bug (gate waits must not exceed weight-read savings). Recurrent states (`KDA`, `delta_net`) cannot change head ownership between prefill and decode.
- **Pipeline (`--pipeline`):** Partitions contiguous layer ranges across stages. Tail/head stages coordinate speculative capture, drafting, and judging (`ds4_spec_pipeline_cycle`), and stages serialize checkpoints via `stage.payload_shape`. Full GLM-5.3 runs no drafter in pipeline or tensor modes until verify is exact (`supervisor/defaults.tsv`).
- **Co-Prefill (`--co-prefill`):** Helper Mac accelerates long-prompt prefill slices (`DS4_DIST_MSG_HELPER_*`, `_Static_assert`ed frame sizes in `engine/ds4_coprefill.c`), carrying hidden/KV state and image encodings back to the leader.

## Transport & Striping

- Mesh runs over Thunderbolt RDMA (`ibv_*`), falling back to TCP only when no RDMA path exists (logged explicitly).
- Transfers `>= 40 KiB` stripe across every active cable; small decode gates and verify blocks stay on one cable to avoid jitter.
- Test link transport with `make -C engine test-tp-link` / `test-tp-rdma` / `test-tp-tcp` — never start a model by hand for transport testing.

## Protocol, Memory Model & Invariants

- **HELLO agreement (`tp_split_switches[]`):** Every split-affecting `DS4_*` env var must be registered in `tp_split_switches[]` (`engine/ds4_tp.c`, `_Static_assert` capped at `<= 62`) so ranks refuse mismatched schedules at HELLO instead of hanging mid-forward.
- **Gate scheduling & block alignment:** Attach gate schedules before binding slabs (`ds4_tp_set_gate_schedule`). Dense/Q8_0 splits must respect family block alignment; `DS4_TP_PREFILL_DROP` requires lockstep cancellation checks at chunk boundaries.
- **Metal memory ordering & checksums (MSL §4.8, §6.10.1):** Coherent gate buffers require `coherent(device)` and explicit atomic visibility. Test poll checksums with non-constant payloads (constant `2.0f` words once summed to `0 mod 2^32`, masking corruption).
- **RDMA Metal buffer registration:** Metal buffers registered for RDMA must be host-backed (`newBufferWithBytesNoCopy:` — Metal-allocated storage fails RDMA registration).
- **Speculative TP sync:** Leader judges sampled or greedy verifications (`ds4_spec_tp_verdict`) and broadcasts verdicts so workers never diverge; verify divergence traps with `DS4_TEST_TP_DIVERGE_POS` and `make -C engine test-metal-tp-spec`.
