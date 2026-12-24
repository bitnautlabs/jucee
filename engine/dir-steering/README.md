# Directional Steering (`engine/dir-steering/`)

Runtime low-rank activation steering (`y - scale * d * dot(d, y)`) via `engine/dir-steering/tools/build_direction.py` and `run_sweep.py` (`--help` for CLI options).

## Calibration & Usage Notes

- **Target FFN first:** FFN output steering is safer as a first target than attention steering (less likely to destabilize retrieval/formatting).
- **Scale range:** Start within `-1.0` to `+2.0`; strong negative scales (`<= -2.0`) frequently induce repetition collapse.
- **Constraints:** Exact-sampling steered drafting must preserve the steered distribution; Qwen3.8 steering is incompatible with `--mtp-model`, SSD streaming, and `--power`. Keep `build_direction.py` `MODEL_PROFILES` aligned with engine layer/hidden dimensions when adding new families.
