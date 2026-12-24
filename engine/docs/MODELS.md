# Models and Vision

Shipped model catalog for `engine/download_model.sh` (run `engine/download_model.sh --list-tsv` for authoritative file sizes and repos, `--check` to verify prerequisites; `scripts/repo-lint.py` enforces target parity here and in `SUPPORT_MATRIX.md`). Shipped drafter defaults live in `supervisor/defaults.tsv`.

## Release Targets (`engine/download_model.sh --list-tsv`)

- **DeepSeek V4.1 Flash:** `ds41f-q2` (341 GiB), `ds41f-mxfp4` (467 GiB), `ds41f-vision` (0.9 GiB), `ds41f-dfly2` (7.5 GiB). V4 vision/DSpark files are incompatible with V4.1.
- **GLM-5.3 Flash:** `glm53-q2` (90 GiB), `glm53-q4` (173.2 GiB, Q4_K + Q8_0 attention), `glm53-fp8` (305 GiB, text-only), `glm53-vision` (1.1 GiB), `glm53-dfly2` (5.5 GiB). Keep GLM-5.3 in absorbed MLA form (do not restore expanded KV caches).
- **Qwen3.8 Flash Next:** `qwen38-q2` (137.10 GiB), `qwen38-q4k` (165.11 GiB), `qwen38-vision` (0.6 GiB). Uses built-in MTP drafting.
- **HY4-Flash:** `hy4-flash-q4km` (157 GiB), `hy4-flash-q8` (213.1 GiB), `hy4-vision` (1 GiB), `hy4-dfly2` (0.8 GiB).
- **Muse Spark Open:** `muse-spark-iq2xxs` (210 GiB), `muse-spark-mxfp4` (429.29 GiB), `muse-spark-q8-split` (814 GiB, 10-shard split + imatrix), `muse-spark-vision` (2.0 GiB), `muse-spark-dflash2` (4.4 GiB).
- **Amazon Ergo:** `ergo-q2` (326.54 GiB, 8 shards joined, 43 GiB join space), `ergo-iq2-mxfp4` (428.92 GiB, 10 shards joined, 45 GiB join space), `ergo-mxfp4` (583.00 GiB, 15 shards joined, 43 GiB join space), `ergo-dspark` (3.32 GiB).
- **Mistral 5 Nano:** `mistral5-mxfp4` (51.39 GiB, MXFP4 experts + Q8_0 dense weights, built-in MTP drafting).

Parked targets (`--list-tsv-parked`: DeepSeek V4 Flash, Full GLM-5.3, GLM-5.2, DeepSeek V4 Pro) stay supported in code but are not offered in the app or release gates.

## Hardware Sizing Guidance

- **64–128 GB Mac:** `mistral5-mxfp4` (resident on 96/128 GB, SSD streaming on 64 GB), `glm53-q2`, `qwen38-q2`, or `hy4-flash-q4km` (with SSD streaming when tight).
- **256 GB Mac:** `glm53-q4`, `qwen38-q4k`, `hy4-flash-q8`, `muse-spark-iq2xxs`, or `ds41f-q2` / `ergo-q2` via SSD streaming.
- **512 GB Mac / Multi-Mac pair:** `ds41f-q2`, `ds41f-mxfp4`, `muse-spark-mxfp4`, `ergo-q2`, `ergo-iq2-mxfp4`, `ergo-mxfp4`, or split clusters across Thunderbolt 5 RDMA. Place streamed GGUFs on internal NVMe SSDs for low-latency expert reads (`engine/docs/SSD_STREAMING.md`).
