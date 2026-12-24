# Speculative Decoding

Drafting architectures and exact-verification contracts across model families (`engine/core/ds4_core_spec.c`, `engine/core/ds4_core_dflash.c`, `engine/core/ds4_core_dspark.m`). Authoritative shipped drafter matrix by family and launch mode lives in `supervisor/defaults.tsv` (checked by `scripts/long-path-gate.py` and `scripts/defaults-check.py`).

## Drafting Architectures

- **DFly2 (`--dflash --mtp-model`):** Default drafter for DeepSeek V4.1 Flash, GLM-5.3 Flash, and HY4-Flash across solo, tensor, and pipeline modes (cost-adaptive verify window; `DS4_GLM_DFLY2=0` falls back to GLM built-in MTP).
- **DFlash 2 (`--dflash --mtp-model`):** Default drafter for Muse Spark Open (solo, tensor, pipeline) and Full GLM-5.3 (solo only; disabled on Full GLM-5.3 tensor and pipeline modes until verify is exact). Uses cost-adaptive block sizes (`<= DS4_DFLASH_MAX_BLOCK`) and shadow-draft gating (`test_dflash_proof`).
- **DSpark (`--dspark --mtp-model`):** Default drafter for Amazon Ergo and DeepSeek V4 Flash (causal sliding-window drafter with Markov logits head and phased exact verify).
- **Built-in MTP (`--mtp`):** Default drafter for Qwen3.8 Flash Next across solo, tensor, and pipeline modes (`DS4_QWEN4_MTP_DEPTH`).

## Verification, State Rollback & Exact Sampling

- **Sampling exactness (`--mtp-exact-sampling`):** On sampled requests, verify accepts each draft token with target/draft rejection probability and resamples the first rejection from the residual distribution (`ds4_spec_keep_sampled`, `ds4_spec_tp_verdict`). On tensor/pipeline runs, the leader/head judges and broadcasts the exact verdict to workers; seed batching stays disabled under exact sampling.
- **Greedy parity vs near-tie rounding:** Verify-block kernels must match plain 1-token decode bit-for-bit on identical hardware (`test_metal_tp_spec`, `test_dspark_eos_contract.py`); cross-GPU or reduction-order near-ties remain governed by the official quality budget (`CONTRIBUTING.md`).
- **Stop/token boundaries:** `ds4_session_set_block_limit` caps drafted windows at `max_tokens` and stop boundaries so discarded speculative tokens never trigger KV rebuilds (`engine/docs/METAL_DSPARK_CORRECTNESS.md`).
- **GLM KDA state rollback (`DS4_GLM53_ROLLBACK_SWAP`):** Recurrent KDA layers keep ping/pong spare state slots so rejected verify tokens restore cleanly (`test_glm53_kda`); verify-state memory estimates must include both spare slots so planner budgets stay exact.
- **SSD-streamed targets:** Streamed external drafters are on by default for Muse Spark Open DFlash 2, Amazon Ergo DSpark, and single-Mac full GLM 5.3 DFlash 2. `DS4_STREAMED_DRAFTERS=0` opts out. DeepSeek V4.1 Flash DFly2 remains opt-in for SSD streaming because its low-residency 128 GB MBP case regressed even with the larger cache. GLM 5.3 Flash streaming keeps built-in MTP, while Qwen3.8 Flash Next streaming MTP and HY4-Flash streaming drafting are not supported.
