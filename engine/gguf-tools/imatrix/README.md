# DS4 Imatrix Pipeline

Legacy routed-MoE importance-matrix calibration pipeline (`engine/gguf-tools/imatrix/`). Run `ds4 --help` (`--imatrix-*`) and `deepseek4-quantize --help` (`--imatrix*`) for CLI flags; dataset notes live in `dataset/README.md`.

## Notes

- Collects per-expert activation statistics (`entry length = n_expert * n_columns`) on FFN-normed `gate_exps`/`up_exps` inputs and route-weighted SwiGLU `down_exps` inputs.
- Use the combined `dataset/rendered_prompts.txt` for calibration; split think/nothink files are for ablations only.
- Legacy llama.cpp `.dat` imatrix files remain format-compatible only after DS4-specific tensor name mapping and per-expert slicing. Evaluate resulting GGUFs with `engine/gguf-tools/quality-testing/score_official`.
