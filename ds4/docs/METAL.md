# Metal on Apple Silicon

Build with `make` inside `ds4/` (requires Xcode Command Line Tools on Apple Silicon macOS).

## Memory Sizing & Limits

- Whole-model Metal execution maps weights lazily via `mmap` and sizes budgets from `iogpu.wired_limit_mb` (falling back to 70% of physical RAM when unset).
- Multi-Mac runs scale from `N = 2` up to 8 ranks (`--tp-workers N`; see `ds4/docs/DISTRIBUTED.md`).
- `--power` duty-cycle throttling is unsupported on DeepSeek V4.1, GLM-5.3, and Qwen3.8.
- Download release models with `ds4/download_model.sh --list-tsv` (`ds4/docs/MODELS.md`) and run them through the installed Jucee app (`CONTRIBUTING.md`).
