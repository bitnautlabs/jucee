# Official-Continuation Quality Testing

Teacher-forced per-token log-probability (NLL) harness (`engine/gguf-tools/quality-testing/`). Build with `make -C engine/gguf-tools quality-score` (`quality-llama-score` for llama.cpp); inspect `--help` on `collect_official.py`, `score_official`, `compare_scores.py`, `validate_scores.py`, and `compare_frontier_logits.py`, and run unit tests with `python3 -m unittest discover -s engine/gguf-tools/quality-testing/tests`.

## Why Per-Token NLL & Fixture Rules

- **Teacher-forced NLL over argmax:** Argmax parity misses large logit drift (a 64K run can show max abs logit diff >7 while keeping identical argmax). Lower `avg_nll` on independent-teacher official continuations measures true distribution fidelity (`scripts/quality-gate.py`).
- **Match checkpoints strictly:** Never cross-score `-0731` vs `pre-0731` or `pro` vs `pro-0813`, and never overwrite `data/flash` (DeepSeek API aliases redirect legacy Flash names to V4.1). Note that Alibaba hosted Flash endpoints are not guaranteed byte-identical to Flash Next, and Z.AI supplies no API logprobs (do not report zero diff as parity — verify `api_coverage > 0`).
- **Official production gating:** Always collect and verify production quality gates through the installed app's Benchmark and `scripts/quality-gate.py` (`CONTRIBUTING.md`).
