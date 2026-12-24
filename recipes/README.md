# Recipes

Reproducible shell scripts that build model and drafter GGUFs from upstream weights (`MODELS=${MODELS:-$HOME/Models}`). Every conversion must run with no active inference workload on the machine. Rejected experiments keep their script here with measured rejection reasons while deleting weights and registry entries on every Mac.

## Active Shipped Recipes

- `dsv41-dfly2/dsv41-dfly2.sh` — DeepSeek V4.1 Flash DFly2 drafter (`ds41f-dfly2`, MXFP4 + Q8_0 attention; default drafter per `supervisor/defaults.tsv`).
- `glm53-dfly2/glm53-dfly2.sh` — GLM-5.3 Flash DFly2 drafter (`glm53-dfly2`, Q4_K experts/dense + Q8_0 MLA; default drafter per `supervisor/defaults.tsv`).
- `glm53-flash-q4-q8attn.sh` — GLM-5.3 Flash Q4_K with Q8_0 attention (shipped directly as `download_model.sh glm53-q4`).
- `glm53-dflash2-q8.sh` — Full GLM-5.3 DFlash 2 Q8_0 drafter (`glm53full-dflash2`).
- `muse-spark-dflash2-q8.sh` — Muse Spark Open DFlash 2 Q8_0 drafter (`muse-spark-dflash2`).
- `muse-spark-mxfp4/muse-spark-mxfp4.sh` - Muse Spark Open MXFP4 routed experts (layers 1..60) with Q8_0 edge layers (0, 61) and Q8_0 dense projections (`muse-spark-mxfp4`, from `intel-ai/Muse-Spark-Open-816B-A42B-MXFP4`).
- `hy4-dfly2/hy4-dfly2.sh` — HY4-Flash DFly2 Q8_0 drafter (`hy4-dfly2`).
- `ergo-mxfp4/ergo-mxfp4.sh` — Amazon Ergo lossless native MXFP4 GGUF (`ergo-mxfp4`).
- `ergo-iq2-mxfp4/ergo-iq2-mxfp4.sh` - Amazon Ergo Fresh tier (`ergo-iq2-mxfp4`): IQ2_XXS up + lossless native MXFP4 down routed experts with Q8_0 dense projections (10 shards, 428.92 GiB joined).
- `ergo-q2-dense-q8.sh` - Amazon Ergo Squeezed tier (`ergo-q2`): IQ2_XXS/Q2_K with Q8_0 attention, shared-expert and leading dense projections (326.54 GiB).
- `ergo-dspark/ergo-dspark-q8.sh` — Amazon Ergo DSpark Q8_0 drafter (`ergo-dspark`).
- `ds41f-collect-imatrix.sh` - DeepSeek V4.1 Flash stratified multi-domain imatrix collector (`--metal --ssd-streaming`).
- `ds41f-mxfp4-to-q2.sh` - DeepSeek V4.1 Flash native MXFP4 GGUF to calibrated `IQ2_XXS`/`Q2_K` (`ds41f-q2`) converter.

## Experimental / Candidate Recipes

Unmeasured or non-default experimental builds (not shipped as release defaults):
- `glm53-flash-q2-dense-q4.sh` — GLM-5.3 Flash Q2 routed experts with Q4_K dense projections.
- `ds4f-vision-q2q4-dense-q4.sh` — DeepSeek V4 Flash Vision mixed Q2/Q4 with Q4_K dense.
- `ds4f-vision-q8k-experts.sh` — DeepSeek V4 Flash Vision with Q8_K routed experts.
- `qwen38-iq2xxs-mxfp4down.sh` — Qwen3.8 Flash Next IQ2_XXS with MXFP4 down projections.
- `muse-spark-q2k-q4k.sh` — Muse Spark Open Q2_K/Q4_K build from ggml-org Q8_0 shards.

## Rejected Experiments

Kept as negative records (weights deleted from Macs):
- `qwen38-q4-q6proj.sh` (2026-10-17, M5 Ultra 256 GB): promoting Qwen3.8 Q4_K projections to Q6_K added ~10 GB for negligible NLL improvement (<0.2%) while costing decode throughput.
- `qwen38-q4-mixq4kq6k.sh` (2026-10-17, M5 Ultra 256 GB): mixed Q4_K/Q6_K experts did not justify the footprint/speed tradeoff over standard `qwen38-q4k`.
- `qwen38-q4-hcq8.sh` (2026-10-17, M5 Ultra 256 GB): Q8_0 hyper-connection projections gave no measurable quality gain on the official score set.

- `mistral5-mxfp4.sh` — convert `mistralai/NemoChonk-Nano-95B-A7B-Preview` to the mistral5 MXFP4 GGUF.
- `mistral5-w1-quant.sh` — requantize only the Mistral 5 Nano routed w1 experts (w2 stays native MXFP4) to `IQ2_XXS` or `Q2_K` (`W1_QUANT`), for the 64 GB resident tier.
